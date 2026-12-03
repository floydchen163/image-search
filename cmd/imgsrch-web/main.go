// imgsrch-web 以图搜图 Web demo（net/http）：
//   GET  /                   前端页面
//   GET  /files/...          静态文件（data/ 下的缩略图与裁图）
//   GET  /api/images         库内图片列表
//   POST /api/search         上传图片检索（multipart: file）
//   GET  /api/similar/{id}   按库内图片 ID 检索
//   POST /api/build          网页触发建库（后台执行）
//   GET  /api/build/status   建库进度
package main

import (
	"encoding/json"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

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

	buildMu  sync.Mutex
	jbuild   buildJob
}

// ---------- 视图模型 ----------

type viewResult struct {
	ImageID   string      `json:"image_id"`
	Score     float64     `json:"score"`
	BestSim   float64     `json:"best_sim"`
	ClassName string      `json:"class_name"`
	ThumbURL  string      `json:"thumb_url"`
	CropURL   string      `json:"crop_url"`
	Box       [4]float64  `json:"box"`
	NHits     int         `json:"n_hits"`
}

func (s *server) toViews(results []engine.Result) []viewResult {
	out := make([]viewResult, 0, len(results))
	for _, r := range results {
		out = append(out, viewResult{
			ImageID: r.ImageID, Score: r.Score, BestSim: r.BestSim, ClassName: r.ClassName,
			ThumbURL: s.urlFor(r.ThumbPath), CropURL: s.urlFor(r.CropPath),
			Box: r.Box, NHits: r.NHits,
		})
	}
	return out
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
		items = append(items, map[string]any{
			"image_id": e.ImageID, "name": e.SrcName,
			"thumb_url": s.urlFor(filepath.Join(s.dataDir, e.ThumbPath)),
			"num_objects": e.NumObjects,
		})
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
	se, err := engine.NewSearcher(s.cfg)
	if err != nil {
		writeJSON(w, 500, map[string]string{"detail": err.Error()})
		return
	}
	defer se.Close()
	res, err := se.SearchImage(pil, topk, "")
	if err != nil {
		writeJSON(w, 500, map[string]string{"detail": err.Error()})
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
	se, err := engine.NewSearcher(s.cfg)
	if err != nil {
		writeJSON(w, 500, map[string]string{"detail": err.Error()})
		return
	}
	defer se.Close()
	res, err := se.SearchByID(id, topk, "")
	if err != nil {
		writeJSON(w, 404, map[string]string{"detail": err.Error()})
		return
	}
	writeJSON(w, 200, map[string]any{"results": s.toViews(res)})
}

// ---------- 网页建库 ----------

type buildJob struct {
	State    string  `json:"state"`
	Done     int     `json:"done"`
	Total    int     `json:"total"`
	Vectors  int     `json:"vectors"`
	ElapsedS float64 `json:"elapsed_s"`
	Summary  *buildpipe.Summary `json:"summary"`
	Error    string  `json:"error"`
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
