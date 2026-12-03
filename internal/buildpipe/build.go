// Package buildpipe 建库主流程（对应 Python 版 build.py）。
package buildpipe

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/cxf/image-search-go/internal/config"
	"github.com/cxf/image-search-go/internal/infer"
	"github.com/cxf/image-search-go/internal/store"
	"github.com/cxf/image-search-go/internal/vision"
)

var exts = map[string]bool{".jpg": true, ".jpeg": true, ".png": true, ".webp": true, ".bmp": true, ".tif": true, ".tiff": true}

// Manifest 一张库图的元信息。
type Manifest struct {
	ImageID    string `json:"image_id"`
	SrcName    string `json:"src_name"`
	SrcPath    string `json:"src_path"`
	ThumbPath  string `json:"thumb_path"`
	Size       []int  `json:"size"`
	NumObjects int    `json:"num_objects"`
	Digest     string `json:"digest,omitempty"` // 内容指纹，重建 manifest 时用于识别同一图片
}

// Summary 建库统计。
type Summary struct {
	Images       int      `json:"images"`  // 库内图片总数
	Objects      int      `json:"objects"` // 库内向量总数
	Dim          int      `json:"dim"`
	ZvecPath     string   `json:"zvec_path"`
	ElapsedS     float64  `json:"elapsed_s"`
	Skipped      int      `json:"skipped,omitempty"`       // 因图片内容重复而跳过、未重复提取/存储的图片数
	SkippedNames []string `json:"skipped_names,omitempty"` // 被跳过的图片文件名
}

// Progress 进度回调。
type Progress func(done, total, vectors int, elapsed float64)

// Options 建库参数。
type Options struct {
	Inputs []string
	Append bool
}

// Item 一张待入库图片。
type Item struct {
	SrcPath string   // 磁盘路径（上传图已落盘）
	IDKey   string   // image_id 的哈希输入（文件路径或 upload/xxx）
	SrcName string   // 展示用文件名
	Digest  [32]byte // 内容指纹（原始字节 SHA-256），用于去重；零值表示不检测
}

// UploadImage 上传的图片（内存中）。
type UploadImage struct {
	Name string
	Data []byte
}

func resolveInputs(paths []string) ([]string, error) {
	var images []string
	for _, p := range paths {
		abs, _ := filepath.Abs(p)
		st, err := os.Stat(abs)
		if err != nil {
			return nil, fmt.Errorf("无效输入: %s", p)
		}
		if st.IsDir() {
			err := filepath.Walk(abs, func(path string, info os.FileInfo, err error) error {
				if err != nil || info.IsDir() {
					return err
				}
				if exts[strings.ToLower(filepath.Ext(path))] {
					images = append(images, path)
				}
				return nil
			})
			if err != nil {
				return nil, err
			}
		} else if exts[strings.ToLower(filepath.Ext(abs))] {
			images = append(images, abs)
		}
	}
	sort.Strings(images)
	return images, nil
}

func relToData(p string) string {
	rel, err := filepath.Rel(config.DataDir(), p)
	if err != nil || strings.HasPrefix(rel, "..") {
		return p
	}
	return filepath.ToSlash(rel)
}

// Run 建库。
func Run(cfg config.Config, opt Options, progress Progress) (Summary, error) {
	started := time.Now()
	inputs := opt.Inputs
	if len(inputs) == 0 {
		inputs = []string{config.DefaultBuildInput()}
	}
	images, err := resolveInputs(inputs)
	if err != nil {
		return Summary{}, err
	}
	if len(images) == 0 {
		return Summary{}, fmt.Errorf("没有找到任何图片")
	}
	if err := os.MkdirAll(config.ThumbsDir(), 0o755); err != nil {
		return Summary{}, err
	}
	if err := os.MkdirAll(config.CropsDir(), 0o755); err != nil {
		return Summary{}, err
	}
	if err := infer.EnsureEnv(cfg.OrtLib); err != nil {
		return Summary{}, err
	}

	// 目标主键前缀由来源决定：文件路径哈希 / 上传内容哈希。
	items := make([]Item, 0, len(images))
	for _, p := range images {
		abs, _ := filepath.Abs(p)
		items = append(items, Item{SrcPath: abs, IDKey: abs, SrcName: filepath.Base(p)})
	}
	// 清空重建（append=false）不能拿旧 manifest 的指纹去跳过：否则会把全部旧图当成
	// 「已在库内」跳过，重建出一个空库。只有同批内部的重复才跳过。
	known := manifestByDigest(LoadManifest())
	if !opt.Append {
		known = make(map[[32]byte]Manifest)
	}
	return process(cfg, opt.Append, items, known, started, progress)
}

// ProcessUploads 把上传图片落盘并加入库。
// createIfMissing=true 时会初始化空库（zvec 必须先建集合才能打开）。
// 与库内已有图片内容相同（或本批重复）的图片不重复提取/存储，计入 Summary.Skipped。
func ProcessUploads(cfg config.Config, images []UploadImage, uploadDir string, appendMode bool, createIfMissing bool, progress Progress) (Summary, error) {
	started := time.Now()
	if len(images) == 0 {
		return Summary{}, fmt.Errorf("没有上传图片")
	}
	if err := os.MkdirAll(uploadDir, 0o755); err != nil {
		return Summary{}, err
	}
	items := make([]Item, 0, len(images))
	digests := make(map[[32]byte]Manifest, len(images))
	dupNames := map[string]string{} // 本批重复的上传文件名 -> 首个出现的文件名
	skipped := 0
	for _, u := range images {
		if !exts[strings.ToLower(filepath.Ext(u.Name))] {
			return Summary{}, fmt.Errorf("不支持的图片格式: %s", u.Name)
		}
		digest := sha256.Sum256(u.Data)
		// 同一批上传里重复选了同一张图：内容相同，只处理第一次。
		if first, ok := digests[digest]; ok {
			dupNames[u.Name] = first.SrcName
			skipped++
			continue
		}
		// 文件名加短哈希前缀，避免同名覆盖
		base := fmt.Sprintf("%s_%s", infer.HashID(string(u.Data))[:8], filepath.Base(u.Name))
		dst := filepath.Join(uploadDir, base)
		if err := os.WriteFile(dst, u.Data, 0o644); err != nil {
			return Summary{}, err
		}
		srcName := filepath.Base(u.Name)
		items = append(items, Item{
			SrcPath: dst, IDKey: "upload/" + base, SrcName: srcName,
			Digest: digest,
		})
		digests[digest] = Manifest{SrcName: srcName}
	}
	sum, err := process(cfg, appendMode || createIfMissing, items, manifestByDigest(LoadManifest()), started, progress)
	if err != nil {
		return sum, err
	}
	sum.Skipped += skipped
	sum.SkippedNames = append(sum.SkippedNames, sortedKeys(dupNames)...)
	return sum, nil
}

func sortedKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// imageDigest 计算图片内容指纹（原始字节的 SHA-256）：同一文件无论复制/改名/放到哪个目录，
// 指纹都相同。返回零值表示文件无法读取。
func imageDigest(srcPath string) [32]byte {
	var zero [32]byte
	f, err := os.Open(srcPath)
	if err != nil {
		return zero
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return zero
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

// manifestByDigest 按内容指纹索引库内已有图片。
func manifestByDigest(manifest []Manifest) map[[32]byte]Manifest {
	m := make(map[[32]byte]Manifest, len(manifest))
	for _, e := range manifest {
		if e.Digest != "" && e.Digest != zeroDigest {
			m[parseDigest(e.Digest)] = e
		}
	}
	return m
}

const zeroDigest = "0000000000000000000000000000000000000000000000000000000000000000"

func digestString(d [32]byte) string { return hex.EncodeToString(d[:]) }
func parseDigest(s string) [32]byte {
	var d [32]byte
	b, err := hex.DecodeString(s)
	if err != nil || len(b) != 32 {
		return d
	}
	copy(d[:], b)
	return d
}

// process 对一组图片完成检测/提特征/写库/写 manifest。
// 同一张图（内容指纹相同，无论文件名/路径/来源）只检测/提特征/入库一次：
// 批内重复与库内已有的图片都跳过，不重复存储特征。
//
// 库写端与检索端共享同一 zvec 打开（同进程内查询不受影响）；append=false 时
// 库在旁路重建，失败自动回滚旧库，成功（Commit）后查询自动切到新库。
func process(cfg config.Config, appendMode bool, items []Item, known map[[32]byte]Manifest, started time.Time, progress Progress) (Summary, error) {
	if err := infer.EnsureEnv(cfg.OrtLib); err != nil {
		return Summary{}, err
	}
	if err := os.MkdirAll(config.ThumbsDir(), 0o755); err != nil {
		return Summary{}, err
	}
	if err := os.MkdirAll(config.CropsDir(), 0o755); err != nil {
		return Summary{}, err
	}
	w, err := store.BuildWriter(cfg, appendMode)
	if err != nil {
		return Summary{}, err
	}
	defer w.Close() // 未 Commit 的重建在此回滚
	rebuilder, isRebuild := w.(*store.Rebuilder)

	var manifest []Manifest
	if appendMode {
		manifest = LoadManifest()
	}
	var skipped []string
	newEntries := make([]Manifest, 0, len(items)) // 本次新写入的条目
	t0 := time.Now()
	fail := func(err error) (Summary, error) {
		if isRebuild {
			w.Close() // 回滚旧库（manifest 未改动，旧库保持完整）
		}
		return Summary{}, err
	}
	for idx, it := range items {
		// 磁盘图片先按原始字节算指纹（上传图在建 item 时已算好）。
		if it.Digest == [32]byte{} {
			it.Digest = imageDigest(it.SrcPath)
		}
		// 同一张图（内容指纹相同，无论文件名/路径/来源）只提取、存储一次：
		// 库内已有（含本批已写入）且可能是同一内容时，直接跳过。
		if it.Digest != [32]byte{} {
			if _, ok := known[it.Digest]; ok {
				skipped = append(skipped, it.SrcName)
				continue
			}
		}
		out, err := processOne(cfg, w, it, appendMode)
		if err != nil {
			return fail(err)
		}
		if out.skipped {
			continue
		}
		if it.Digest != [32]byte{} {
			out.entry.Digest = digestString(it.Digest)
			known[it.Digest] = out.entry
		}
		newEntries = append(newEntries, out.entry)
		if progress != nil && (idx%20 == 0 || idx == len(items)-1) {
			progress(idx+1, len(items), out.vectors, time.Since(t0).Seconds())
		}
	}
	// manifest 更新：本次重写的 image_id 用新条目替换旧条目。
	replaced := make(map[string]bool, len(newEntries))
	for _, e := range newEntries {
		replaced[e.ImageID] = true
	}
	seen := make(map[string]bool, len(manifest)+len(newEntries))
	merged := make([]Manifest, 0, len(manifest)+len(newEntries))
	for _, e := range manifest {
		if replaced[e.ImageID] || seen[e.ImageID] {
			continue
		}
		seen[e.ImageID] = true
		merged = append(merged, e)
	}
	if isRebuild {
		// 重建：manifest 只保留本次写入的图片；旧图缩略图/裁图保留（后面可能被再建库复用）。
		merged = nil
	}
	manifest = append(merged, newEntries...)

	// 先把 manifest 原子写到临时文件（未替换），再落库、最后替换 manifest：
	// 任何一步失败都不会出现「manifest 指向不存在的向量」。
	// 重建由 store.Rebuilder.Commit 统一完成「manifest 就位 + 集合换名」。
	if err := saveManifestTemp(manifest); err != nil {
		return fail(err)
	}
	if isRebuild {
		if err := rebuilder.Commit(); err != nil {
			return Summary{}, fmt.Errorf("建库落盘失败: %w", err)
		}
	} else {
		if err := w.Commit(); err != nil {
			return Summary{}, err
		}
		if err := commitManifestTemp(); err != nil {
			return Summary{}, err
		}
	}
	totalInLib := 0
	for _, m := range manifest {
		totalInLib += m.NumObjects
	}
	return Summary{
		Images: len(manifest), Objects: totalInLib, Dim: store.Dim,
		ZvecPath: config.ZvecPath(), ElapsedS: round2(time.Since(started).Seconds()),
		Skipped: len(skipped), SkippedNames: skipped,
	}, nil
}

type outcome struct {
	skipped bool
	imageID string
	entry   Manifest
	vectors int
}

// processOne 处理单张图：检测、提特征、写库。appendMode 时同 ID 旧文档先删再写。
func processOne(cfg config.Config, w store.WriteHandle, it Item, appendMode bool) (outcome, error) {
	rgb, err := vision.LoadRGB(it.SrcPath)
	if err != nil {
		fmt.Printf("  ! 跳过无法读取的图片 %s: %v\n", it.SrcPath, err)
		return outcome{skipped: true}, nil
	}
	bgr := swapRB(rgb)
	din := vision.Letterbox(bgr, cfg.DetImgsz)
	objs, err := infer.DetectLetterbox(cfg, din.CHW, din)
	if err != nil {
		return outcome{}, err
	}
	imageID := infer.HashID(it.IDKey)
	thumbPath := filepath.Join(config.ThumbsDir(), imageID+".jpg")
	if _, err := os.Stat(thumbPath); err != nil {
		if err := vision.SaveJPEG(vision.Thumbnail(rgb, 320), thumbPath, 85); err != nil {
			return outcome{}, err
		}
	}

	// 批处理：目标裁图 + 整图一起提特征
	batches := make([][3 * 224 * 224]float32, 0, len(objs)+1)
	cropPaths := make([]string, 0, len(objs))
	for j, o := range objs {
		crop := vision.Crop(rgb, int(o.Box[0]), int(o.Box[1]), int(o.Box[2]), int(o.Box[3]))
		cp := filepath.Join(config.CropsDir(), fmt.Sprintf("%s_%d.jpg", imageID, j))
		if _, err := os.Stat(cp); err != nil {
			if err := vision.SaveJPEG(crop, cp, 90); err != nil {
				return outcome{}, err
			}
		}
		cropPaths = append(cropPaths, cp)
		batches = append(batches, to224(vision.EmbedInput(crop, cfg.EmbedSize)))
	}
	batches = append(batches, to224(vision.EmbedInput(rgb, cfg.EmbedSize)))
	vecs, err := infer.Embed(cfg, batches)
	if err != nil {
		return outcome{}, err
	}

	rows := make([]store.Row, 0, len(objs)+1)
	for j, o := range objs {
		rows = append(rows, store.Row{
			DocID: fmt.Sprintf("%s_%d", imageID, j), Vector: vecs[j],
			ImageID: imageID, SrcName: it.SrcName,
			CropPath: relToData(cropPaths[j]), ThumbPath: relToData(thumbPath),
			ClassName: o.ClassName, ClassID: o.ClassID,
			W: int(o.Box[2] - o.Box[0]), H: int(o.Box[3] - o.Box[1]),
			Score: o.Score,
			X1:    o.Box[0], Y1: o.Box[1], X2: o.Box[2], Y2: o.Box[3],
		})
	}
	wOn, hOn := rgb.Bounds().Dx(), rgb.Bounds().Dy()
	rows = append(rows, store.Row{
		DocID: imageID + "_full", Vector: vecs[len(vecs)-1],
		ImageID: imageID, SrcName: it.SrcName,
		CropPath: relToData(thumbPath), ThumbPath: relToData(thumbPath),
		ClassName: store.FullClass, ClassID: -1, W: wOn, H: hOn, Score: -1,
		X1: 0, Y1: 0, X2: float64(wOn), Y2: float64(hOn),
	})
	// append 时旧文档按 PK 删除后 Upsert（zvec 删除后重插同主键会被丢弃，必须用 Upsert），
	// 这样目标数变少时多余的旧 _j 文档也会被清掉。
	if appendMode {
		err = w.Replace(imageID, rows)
	} else {
		err = w.Insert(rows)
	}
	if err != nil {
		return outcome{}, err
	}
	digest := it.Digest
	entry := Manifest{
		ImageID: imageID, SrcName: it.SrcName, SrcPath: it.SrcPath,
		ThumbPath: relToData(thumbPath), Size: []int{wOn, hOn}, NumObjects: len(rows),
	}
	if digest != [32]byte{} {
		entry.Digest = digestString(digest)
	}
	return outcome{
		imageID: imageID,
		entry:   entry,
		vectors: len(rows),
	}, nil
}

// saveManifestTemp 把 manifest 原子写到 <manifest>.tmp 并 fsync（不替换正式文件）。
func saveManifestTemp(m []Manifest) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	path := config.ManifestPath()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path + ".tmp")
	if err != nil {
		return err
	}
	if _, err := f.Write(b); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// commitManifestTemp 用临时文件替换正式 manifest（rename 原子）。
func commitManifestTemp() error {
	path := config.ManifestPath()
	return os.Rename(path+".tmp", path)
}

// LoadManifest 读取 manifest（不存在返回空）。
func LoadManifest() []Manifest {
	b, err := os.ReadFile(config.ManifestPath())
	if err != nil {
		return nil
	}
	var m []Manifest
	_ = json.Unmarshal(b, &m)
	return m
}

func swapRB(img *image.NRGBA) *image.NRGBA {
	b := img.Bounds()
	out := image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	copy(out.Pix, img.Pix)
	for i := 0; i < len(out.Pix); i += 4 {
		out.Pix[i], out.Pix[i+2] = out.Pix[i+2], out.Pix[i]
	}
	return out
}

func to224(v []float32) [3 * 224 * 224]float32 {
	var out [3 * 224 * 224]float32
	copy(out[:], v)
	return out
}

func round2(v float64) float64 { return float64(int(v*100+0.5)) / 100 }
