// imgsrch-web 以图搜图 Web demo（net/http）：
//
//	GET  /                   前端页面
//	GET  /files/...          静态文件（data/ 下的缩略图与裁图）
//	GET  /api/images         库内图片列表
//	POST /api/search         上传图片检索（multipart: file）
//	GET  /api/similar/{id}   按库内图片 ID 检索
//	POST /api/build          网页触发建库（后台执行）
//	GET  /api/build/status   建库进度
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"log"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/cxf/image-search-go/internal/buildpipe"
	"github.com/cxf/image-search-go/internal/config"
	"github.com/cxf/image-search-go/internal/engine"
	"github.com/cxf/image-search-go/internal/infer"
	"github.com/cxf/image-search-go/internal/store"
	"github.com/cxf/image-search-go/internal/vision"
)

type server struct {
	cfg      config.Config
	webDir   string
	dataDir  string
	mu       sync.Mutex
	manifest []buildpipe.Manifest
	sem      chan struct{} // 限并发（ONNX 会话内部有锁，这里只是避免过多线程）

	buildMu sync.Mutex
	jbuild  buildJob

	// 检索端共享复用：建库期间同进程仍可查询（写端与检索端共用同一 zvec 打开）；
	// 重建完成后旧检索端返回 store.ErrClosed，这里自动换新。
	seMu sync.Mutex
	se   *engine.Searcher
}

// getSearcher 取共享检索端（force=true 时丢弃旧的重新打开）。
func (s *server) getSearcher(force bool) (*engine.Searcher, error) {
	s.seMu.Lock()
	defer s.seMu.Unlock()
	if s.se != nil && !force {
		return s.se, nil
	}
	if s.se != nil {
		s.se.Close()
		s.se = nil
	}
	se, err := engine.NewSearcher(s.cfg)
	if err != nil {
		return nil, err
	}
	s.se = se
	return se, nil
}

// dropSearcher 丢弃已失效的检索端（仅当仍是同一个实例）。
func (s *server) dropSearcher(se *engine.Searcher) {
	s.seMu.Lock()
	if s.se == se {
		se.Close()
		s.se = nil
	}
	s.seMu.Unlock()
}

// withSearcher 在共享检索端上执行：库被重建（ErrClosed）时自动重开再试一次。
func (s *server) withSearcher(fn func(*engine.Searcher) error) error {
	var err error
	for attempt := 0; attempt < 6; attempt++ {
		if attempt > 0 {
			time.Sleep(time.Duration(attempt) * 120 * time.Millisecond) // 换库/追加打开的短暂窗口
		}
		var se *engine.Searcher
		if se, err = s.getSearcher(attempt > 0); err != nil {
			return err
		}
		if err = fn(se); err == nil {
			return nil
		}
		if !errors.Is(err, store.ErrClosed) {
			return err
		}
		s.dropSearcher(se)
	}
	return err
}

// writeSearchErr 检索错误 -> HTTP：建库中返回 503（客户端重试即可）。
func writeSearchErr(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, store.ErrBuilding):
		writeJSON(w, 503, map[string]string{"detail": "库正在建库/更新，请稍后重试"})
	case errors.Is(err, store.ErrNoLibrary):
		writeJSON(w, 409, map[string]string{"detail": "向量库不存在，请先建库或上传图片"})
	case errors.Is(err, store.ErrClosed):
		writeJSON(w, 503, map[string]string{"detail": "库正在更新，请稍后重试"})
	default:
		writeJSON(w, 500, map[string]string{"detail": err.Error()})
	}
}

// ---------- 视图模型 ----------

type viewResult struct {
	ImageID   string     `json:"image_id"`
	Score     float64    `json:"score"`
	BestSim   float64    `json:"best_sim"`
	ClassName string     `json:"class_name"`
	ThumbURL  string     `json:"thumb_url"`
	CropURL   string     `json:"crop_url"`
	OrigURL   string     `json:"orig_url"` // 原图（点击缩略图打开）；不在网页可访问范围时为空
	Box       [4]float64 `json:"box"`
	NHits     int        `json:"n_hits"`
}

func (s *server) toViews(results []engine.Result) []viewResult {
	byID := s.manifestByID()
	out := make([]viewResult, 0, len(results))
	for _, r := range results {
		out = append(out, viewResult{
			ImageID: r.ImageID, Score: r.Score, BestSim: r.BestSim, ClassName: r.ClassName,
			ThumbURL: s.urlFor(r.ThumbPath), CropURL: s.urlFor(r.CropPath),
			OrigURL: s.origURLFor(r.ImageID, byID),
			Box:     r.Box, NHits: r.NHits,
		})
	}
	return out
}

// manifestByID 当前 manifest 的 image_id -> 条目。
func (s *server) manifestByID() map[string]buildpipe.Manifest {
	s.mu.Lock()
	defer s.mu.Unlock()
	m := make(map[string]buildpipe.Manifest, len(s.manifest))
	for _, e := range s.manifest {
		m[e.ImageID] = e
	}
	return m
}

// origURLFor 原图地址：本地部署（Web 与库同机）直接给 /files/ 下的磁盘路径；
// 否则（如 Docker 内置样例库的 src_path 指向镜像外）走 /api/orig/{id}，由服务端在
// 样例目录等位置按文件名找原图。都找不到时为空。
func (s *server) origURLFor(imageID string, byID map[string]buildpipe.Manifest) string {
	e, ok := byID[imageID]
	if !ok {
		return ""
	}
	return s.origURLOf(e)
}

// origURLOf 单个 manifest 条目的原图地址（规则见 origURLFor）。
func (s *server) origURLOf(e buildpipe.Manifest) string {
	if u := s.urlFor(e.SrcPath); u != "" {
		return u
	}
	if e.SrcName != "" {
		if _, err := os.Stat(filepath.Join(config.SamplesDir(), "native", filepath.Base(e.SrcName))); err == nil {
			return "/api/orig/" + e.ImageID
		}
	}
	return ""
}

// origPath 原图磁盘路径（ok=false 表示找不到）。
func origPath(e buildpipe.Manifest) (string, bool) {
	if e.SrcPath != "" {
		if st, err := os.Stat(e.SrcPath); err == nil && !st.IsDir() {
			return e.SrcPath, true
		}
	}
	if e.SrcName != "" {
		name := filepath.Base(e.SrcName)
		for _, base := range []string{
			filepath.Join(config.SamplesDir(), "native"),
			config.SamplesDir(),
			filepath.Join(config.DataDir(), "uploads"),
		} {
			p := filepath.Join(base, name)
			if st, err := os.Stat(p); err == nil && !st.IsDir() {
				return p, true
			}
		}
	}
	return "", false
}

// urlFor 绝对磁盘路径 -> /files/ 相对 data/ 的 URL
func (s *server) urlFor(p string) string {
	rel, err := filepath.Rel(s.dataDir, p)
	if err != nil || strings.HasPrefix(rel, "..") {
		return ""
	}
	return "/files/" + filepath.ToSlash(rel)
}

// ---------- 路由 ----------

func (s *server) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/", s.index)
	mux.Handle("/files/", http.StripPrefix("/files/", http.FileServer(http.Dir(s.dataDir))))
	mux.HandleFunc("/api/images", s.apiImages)
	mux.HandleFunc("/api/search", s.apiSearch)
	mux.HandleFunc("/api/similar/", s.apiSimilar)
	mux.HandleFunc("/api/orig/", s.apiOrig)
	mux.HandleFunc("/api/build", s.apiBuild)
	mux.HandleFunc("/api/upload", s.apiUpload)
	mux.HandleFunc("/api/build/status", s.apiBuildStatus)
	return mux
}

func (s *server) index(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	http.ServeFile(w, r, filepath.Join(s.webDir, "index.html"))
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *server) reloadManifest() []buildpipe.Manifest {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.manifest = buildpipe.LoadManifest()
	return s.manifest
}

func (s *server) apiImages(w http.ResponseWriter, r *http.Request) {
	limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
	if limit <= 0 || limit > 2000 {
		limit = 200
	}
	m := s.reloadManifest()
	items := make([]map[string]any, 0, min(limit, len(m)))
	for i, e := range m {
		if i >= limit {
			break
		}
		it := map[string]any{
			"image_id": e.ImageID, "name": e.SrcName,
			"thumb_url":   s.urlFor(filepath.Join(s.dataDir, e.ThumbPath)),
			"num_objects": e.NumObjects,
		}
		if u := s.origURLOf(e); u != "" {
			it["orig_url"] = u
		}
		items = append(items, it)
	}
	writeJSON(w, 200, map[string]any{"total": len(m), "items": items, "dim": store.Dim})
}

func (s *server) apiSearch(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, 405, map[string]string{"detail": "use POST"})
		return
	}
	if err := r.ParseMultipartForm(32 << 20); err != nil {
		writeJSON(w, 400, map[string]string{"detail": "解析上传失败: " + err.Error()})
		return
	}
	f, _, err := r.FormFile("file")
	if err != nil {
		writeJSON(w, 400, map[string]string{"detail": "缺少 file 字段"})
		return
	}
	defer f.Close()
	pil, err := decodeImage(f)
	if err != nil {
		writeJSON(w, 400, map[string]string{"detail": "无法解析图片: " + err.Error()})
		return
	}
	topk := 12
	if v, err := strconv.Atoi(r.URL.Query().Get("topk")); err == nil && v > 0 && v <= 100 {
		topk = v
	}
	s.sem <- struct{}{}
	defer func() { <-s.sem }()
	var res []engine.Result
	if err := s.withSearcher(func(se *engine.Searcher) error {
		var serr error
		res, serr = se.SearchImage(pil, topk, "")
		return serr
	}); err != nil {
		writeSearchErr(w, err)
		return
	}
	if len(res) > topk {
		res = res[:topk]
	}
	writeJSON(w, 200, map[string]any{"results": s.toViews(res), "dim": store.Dim})
}

func decodeImage(r io.Reader) (*image.NRGBA, error) {
	img, _, err := image.Decode(r)
	if err != nil {
		return nil, err
	}
	// 临时落盘再走 vision.LoadRGB 的解码路径？这里直接用通用转换（与 LoadRGB 等价）
	return vision.ToNRGBA(img), nil
}

func (s *server) apiSimilar(w http.ResponseWriter, r *http.Request) {
	id := path.Base(r.URL.Path)
	topk := 12
	if v, err := strconv.Atoi(r.URL.Query().Get("topk")); err == nil && v > 0 && v <= 100 {
		topk = v
	}
	s.sem <- struct{}{}
	defer func() { <-s.sem }()
	var res []engine.Result
	if err := s.withSearcher(func(se *engine.Searcher) error {
		var serr error
		res, serr = se.SearchByID(id, topk, "")
		return serr
	}); err != nil {
		if errors.Is(err, store.ErrBuilding) || errors.Is(err, store.ErrClosed) || errors.Is(err, store.ErrNoLibrary) {
			writeSearchErr(w, err)
			return
		}
		writeJSON(w, 404, map[string]string{"detail": err.Error()})
		return
	}
	writeJSON(w, 200, map[string]any{"results": s.toViews(res)})
}

// apiOrig 返回库内图片的原图（点击缩略图时打开）。manifest 的 src_path 不可用时
// 按文件名到样例目录/上传目录找；找不到返回 404。
func (s *server) apiOrig(w http.ResponseWriter, r *http.Request) {
	id := path.Base(r.URL.Path)
	e, ok := s.manifestByID()[id]
	if !ok {
		writeJSON(w, 404, map[string]string{"detail": "库里没有 image_id=" + id})
		return
	}
	p, ok := origPath(e)
	if !ok {
		writeJSON(w, 404, map[string]string{"detail": "找不到原图文件: " + e.SrcName})
		return
	}
	w.Header().Set("Cache-Control", "private, max-age=3600")
	http.ServeFile(w, r, p)
}

// ---------- 网页建库 ----------

type buildJob struct {
	State    string             `json:"state"`
	Done     int                `json:"done"`
	Total    int                `json:"total"`
	Vectors  int                `json:"vectors"`
	ElapsedS float64            `json:"elapsed_s"`
	Summary  *buildpipe.Summary `json:"summary"`
	Error    string             `json:"error"`
}

type buildReq struct {
	Images []string `json:"images"`
	Append bool     `json:"append"`
}

func (s *server) apiBuild(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, 405, map[string]string{"detail": "use POST"})
		return
	}
	var req buildReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, 400, map[string]string{"detail": err.Error()})
		return
	}
	if len(req.Images) == 0 || (len(req.Images) == 1 && req.Images[0] == "samples") {
		req.Images = []string{config.DefaultBuildInput()}
	}
	for _, p := range req.Images {
		if _, err := filepath.Abs(p); err != nil {
			writeJSON(w, 400, map[string]string{"detail": "路径无效: " + p})
			return
		}
	}
	if err := s.startBuild(func(progress buildpipe.Progress) (buildpipe.Summary, error) {
		return buildpipe.Run(s.cfg, buildpipe.Options{Inputs: req.Images, Append: req.Append}, progress)
	}); err != nil {
		writeJSON(w, 409, map[string]string{"detail": err.Error()})
		return
	}
	writeJSON(w, 200, map[string]bool{"ok": true})
}

// startBuild 互斥地启动一个后台建库任务；返回错误表示已有任务在跑。
func (s *server) startBuild(fn func(progress buildpipe.Progress) (buildpipe.Summary, error)) error {
	s.buildMu.Lock()
	if s.jbuild.State == "running" {
		s.buildMu.Unlock()
		return fmt.Errorf("已有建库任务在进行中")
	}
	s.jbuild = buildJob{State: "running"}
	s.buildMu.Unlock()
	go func() {
		sum, err := fn(func(done, total, vectors int, elapsed float64) {
			s.buildMu.Lock()
			s.jbuild.Done, s.jbuild.Total, s.jbuild.Vectors, s.jbuild.ElapsedS = done, total, vectors, elapsed
			s.buildMu.Unlock()
		})
		s.buildMu.Lock()
		defer s.buildMu.Unlock()
		if err != nil {
			s.jbuild.State = "error"
			s.jbuild.Error = err.Error()
			return
		}
		s.jbuild.State = "done"
		s.jbuild.Summary = &sum
		s.jbuild.ElapsedS = sum.ElapsedS
		s.reloadManifest()
	}()
	return nil
}

// apiUpload 接收用户上传的图片并追加进库（multipart: file 可多个）。
// 若库为空会自动初始化。
func (s *server) apiUpload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, 405, map[string]string{"detail": "use POST"})
		return
	}
	if err := r.ParseMultipartForm(256 << 20); err != nil {
		writeJSON(w, 400, map[string]string{"detail": "解析上传失败: " + err.Error()})
		return
	}
	files := r.MultipartForm.File["files"]
	if len(files) == 0 {
		files = r.MultipartForm.File["file"]
	}
	if len(files) == 0 {
		writeJSON(w, 400, map[string]string{"detail": "缺少 file 字段"})
		return
	}
	var imgs []buildpipe.UploadImage
	for _, fh := range files {
		f, err := fh.Open()
		if err != nil {
			writeJSON(w, 400, map[string]string{"detail": err.Error()})
			return
		}
		data, rerr := io.ReadAll(io.LimitReader(f, 32<<20))
		f.Close()
		if rerr != nil {
			writeJSON(w, 400, map[string]string{"detail": rerr.Error()})
			return
		}
		imgs = append(imgs, buildpipe.UploadImage{Name: fh.Filename, Data: data})
	}
	uploadDir := filepath.Join(s.dataDir, "uploads")
	createIfMissing := len(buildpipe.LoadManifest()) == 0
	if err := s.startBuild(func(progress buildpipe.Progress) (buildpipe.Summary, error) {
		return buildpipe.ProcessUploads(s.cfg, imgs, uploadDir, true, createIfMissing, progress)
	}); err != nil {
		writeJSON(w, 409, map[string]string{"detail": err.Error()})
		return
	}
	writeJSON(w, 200, map[string]any{"ok": true, "count": len(imgs)})
}

func (s *server) apiBuildStatus(w http.ResponseWriter, r *http.Request) {
	s.buildMu.Lock()
	job := s.jbuild
	s.buildMu.Unlock()
	writeJSON(w, 200, job)
}

func main() {
	cfg := config.Load()
	if err := infer.EnsureEnv(cfg.OrtLib); err != nil {
		log.Fatal(err)
	}
	dataDir, _ := filepath.Abs(config.DataDir())
	webDir := filepath.Join(config.ROOT(), "web")
	srv := &server{
		cfg: cfg, webDir: webDir, dataDir: dataDir,
		sem: make(chan struct{}, 4),
	}
	srv.reloadManifest()
	// 注意：这里不提前打开 zvec。Web 进程不持有检索端时，命令行 imgsrch build 仍能以写方式
	// 打开库；真正有查询时才打开（同进程建库/查询会共享同一打开，互不影响）。
	host := "127.0.0.1"
	if v := os.Getenv("IMGSRCH_WEB_HOST"); v != "" {
		host = v
	}
	port := "8787"
	if v := os.Getenv("IMGSRCH_WEB_PORT"); v != "" {
		port = v
	}
	addr := host + ":" + port
	log.Printf("imgsrch-web 启动: http://%s  (web=%s, data=%s)", addr, webDir, dataDir)
	log.Fatal(http.ListenAndServe(addr, srv.handler()))
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
