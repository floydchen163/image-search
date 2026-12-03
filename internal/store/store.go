// Package store zvec 向量库封装：
// 每个检测目标一条向量（+整图一条），主键 doc_id，标量字段记录图片/目标元信息。
//
// 并发模型（实测 zvec 的锁语义）：
//   - LOCK 是「打开时锁」：一个进程持有写打开（或只读打开）期间，任何新打开都会失败；
//   - 一旦打开，查询与写入可以在同一句柄上并发进行（已实测）。
//
// 对应的做法：
//   - 同进程内建库与查询共享同一个写打开的集合：建库/上传期间查询照常（能查到已写入的部分）。
//   - 清空重建（append=false）在旁路集合（<zvec>.new-xxx）里进行，旧库保持可查；
//     建库完成后写 manifest，最后「换名 + manifest 换名」两步切换，查询立即看到完整新库。
//   - 跨进程：Web 进程无查询时不持有句柄，命令行建库可直接写；Web 进程有查询持有句柄时，
//     命令行建库会提示「正在建库/查询中」并退出（不阻塞查询、不破坏数据）。
package store

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	zvec "github.com/zvec-ai/zvec-go"

	"github.com/cxf/image-search-go/internal/config"
)

// ErrClosed 检索端失效（库已换库/关闭），调用方应重新打开。
var ErrClosed = errors.New("store: 检索端已失效（库已更新），请重新打开")

// ErrBuilding 库被占用：其他进程持有库（例如 Web 服务正在查询）。
// 查询侧重试即可；建库侧需等对方空闲或先停止对方。
var ErrBuilding = errors.New("库正被其他进程占用（例如 imgsrch-web 正在查询）。请稍后重试，或先停止该进程")

const (
	Field     = "emb"
	FullClass = "full_image"
	Dim       = 384
)

// Row 一条待入库记录（目标或整图）。
type Row struct {
	DocID          string
	Vector         []float32
	ImageID        string
	SrcName        string
	CropPath       string // 相对 data/ 的路径
	ThumbPath      string
	ClassName      string
	ClassID        int
	W, H           int
	Score          float64 // 整图为 -1
	X1, Y1, X2, Y2 float64
}

// Hit 检索命中（目标级）。
type Hit struct {
	DocID     string
	Score     float32 // zvec 返回的余弦距离（1-cos），越小越相似
	ImageID   string
	CropPath  string
	ThumbPath string
	ClassName string
	Box       [4]float64
	Vector    []float32
}

var (
	initOnce sync.Once
	initErr  error
)

// Init 初始化 zvec 运行时。
func Init() error {
	initOnce.Do(func() { initErr = zvec.Initialize(nil) })
	return initErr
}

func newSchema() (*zvec.CollectionSchema, error) {
	s := zvec.NewCollectionSchema("objects")
	for _, f := range []string{"image_id", "src_name", "crop_path", "thumb_path", "class_name"} {
		s.AddField(zvec.NewFieldSchema(f, zvec.DataTypeString, false, 0))
	}
	for _, f := range []string{"class_id", "w", "h"} {
		s.AddField(zvec.NewFieldSchema(f, zvec.DataTypeInt32, false, 0))
	}
	s.AddField(zvec.NewFieldSchema("score", zvec.DataTypeFloat, false, 0))
	for _, f := range []string{"x1", "y1", "x2", "y2"} {
		s.AddField(zvec.NewFieldSchema(f, zvec.DataTypeFloat, false, 0))
	}
	s.AddField(zvec.NewFieldSchema(Field, zvec.DataTypeVectorFP32, false, Dim))
	return s, nil
}

func newHNSWSchema(cfg config.Config) (*zvec.CollectionSchema, error) {
	s, err := newSchema()
	if err != nil {
		return nil, err
	}
	hnsw, err := zvec.NewHNSWIndexParams(zvec.MetricTypeCosine, cfg.HnswM, cfg.HnswEfConstruct)
	if err != nil {
		return nil, err
	}
	if vf := s.GetField(Field); vf != nil {
		if err := vf.SetIndexParams(hnsw); err != nil {
			return nil, err
		}
	}
	return s, nil
}

var (
	buildMu    sync.Mutex // 同一时间只允许一个建库/上传会话
	writerMu   sync.Mutex // 保护「打开/关闭/换库」这类短操作
	sharedMu   sync.Mutex
	sharedColl *zvec.Collection // 共用写打开（追加/上传/同进程建库时与查询共享）
	sharedRef  int

	curReader atomic.Pointer[Reader] // 当前检索端
	swapping  atomic.Bool            // 正在换库（此时不允许新开检索端）
)

// ---- 检索端 ----

// Reader 检索端。shared=true 表示与写打开共用句柄（关闭时不关句柄）。
type Reader struct {
	cfg    config.Config
	mu     sync.RWMutex
	coll   *zvec.Collection
	shared bool
	alive  atomic.Bool
}

// ErrNoLibrary 库尚未建立。
var ErrNoLibrary = errors.New("store: 向量库不存在，请先建库（imgsrch build）")

func openReader(cfg config.Config, wait time.Duration) (*Reader, error) {
	if err := Init(); err != nil {
		return nil, err
	}
	if r := currentReader(); r != nil {
		return r, nil
	}
	if _, err := os.Stat(config.ZvecPath()); os.IsNotExist(err) && !IsBuilding() {
		return nil, ErrNoLibrary
	}
	deadline := time.Now().Add(wait)
	for {
		if swapping.Load() { // 建库正在换库：稍等
			if time.Now().After(deadline) {
				return nil, ErrBuilding
			}
			time.Sleep(10 * time.Millisecond)
			continue
		}
		sharedMu.Lock()
		if sharedColl != nil {
			r := &Reader{cfg: cfg, coll: sharedColl, shared: true}
			r.alive.Store(true)
			sharedMu.Unlock()
			return installReader(r), nil
		}
		sharedMu.Unlock()

		if !writerMu.TryLock() {
			if time.Now().After(deadline) {
				return nil, ErrBuilding
			}
			time.Sleep(20 * time.Millisecond)
			continue
		}
		opts := zvec.NewCollectionOptions()
		opts.SetReadOnly(true)
		coll, err := zvec.Open(config.ZvecPath(), opts)
		opts.Destroy()
		writerMu.Unlock()
		if err != nil {
			if time.Now().After(deadline) {
				return nil, fmt.Errorf("%w: %v", ErrBuilding, err)
			}
			time.Sleep(50 * time.Millisecond)
			continue
		}
		r := &Reader{cfg: cfg, coll: coll}
		r.alive.Store(true)
		return installReader(r), nil
	}
}

// Open 取检索端（进程内复用）。
// 同进程建库中：复用正在写入的集合；其他进程占着库且等不到时返回 ErrBuilding。
func Open(cfg config.Config) (*Reader, error) { return openReader(cfg, 3*time.Second) }

// TryOpen 同 Open，但被其他进程占用时不等待（立即 ErrBuilding），供 info 等轻量命令使用。
func TryOpen(cfg config.Config) (*Reader, error) { return openReader(cfg, 0) }

// installReader 安装检索端（并发打开时只留一个，另一个立即关闭）。
func installReader(r *Reader) *Reader {
	if curReader.CompareAndSwap(nil, r) {
		return r
	}
	if cur := currentReader(); cur != nil {
		r.closeColl()
		return cur
	}
	// 极端竞态：安装失败且当前为空，重试一次，失败则返回 r（调用方仍可工作）。
	if curReader.CompareAndSwap(nil, r) {
		return r
	}
	return r
}

func currentReader() *Reader {
	if r := curReader.Load(); r != nil && r.alive.Load() {
		return r
	}
	return nil
}

// dropReader 关闭并移除当前检索端（只读句柄这里关闭；共享句柄跟随写端关闭）。
func dropReader() {
	if old := curReader.Swap(nil); old != nil {
		old.closeColl()
	}
}

func (r *Reader) closeColl() {
	if !r.alive.CompareAndSwap(true, false) {
		return
	}
	r.mu.Lock()
	if r.coll != nil && !r.shared {
		r.coll.Close()
	}
	r.coll = nil
	r.mu.Unlock()
}

// Close 参考关：当前共享检索端不在这里关闭（否则每次请求结束关闭再重开，会与建库互相踢锁）。
func (r *Reader) Close() {
	if curReader.Load() == r {
		return
	}
	r.closeColl()
}

func (r *Reader) withColl(fn func(*zvec.Collection) error) error {
	if !r.alive.Load() {
		return ErrClosed
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.coll == nil || !r.alive.Load() {
		return ErrClosed
	}
	return fn(r.coll)
}

// Search 对一个向量做 TopK 查询（filter 为 zvec 过滤表达式，类目用 class_name = 'bus'）。
func (r *Reader) Search(vec []float32, topk int, filter string) ([]Hit, error) {
	q := zvec.NewSearchQuery()
	q.SetFieldName(Field)
	q.SetQueryVector(vec)
	q.SetTopK(topk)
	if filter != "" {
		q.SetFilter(filter)
	}
	q.SetIncludeVector(false)
	var docs []*zvec.Doc
	err := r.withColl(func(coll *zvec.Collection) error {
		var qerr error
		docs, qerr = coll.Query(q)
		return qerr
	})
	q.Destroy()
	if err != nil {
		if errors.Is(err, ErrClosed) {
			return nil, err
		}
		return nil, fmt.Errorf("查询失败: %w", err)
	}
	defer zvec.FreeDocs(docs)
	hits := make([]Hit, 0, len(docs))
	for _, d := range docs {
		h := Hit{
			DocID:     d.GetPK(),
			Score:     d.GetScore(),
			ImageID:   mustStr(d.GetStringField("image_id")),
			CropPath:  mustStr(d.GetStringField("crop_path")),
			ThumbPath: mustStr(d.GetStringField("thumb_path")),
			ClassName: mustStr(d.GetStringField("class_name")),
		}
		x1, _ := d.GetFloatField("x1")
		y1, _ := d.GetFloatField("y1")
		x2, _ := d.GetFloatField("x2")
		y2, _ := d.GetFloatField("y2")
		h.Box = [4]float64{float64(x1), float64(y1), float64(x2), float64(y2)}
		hits = append(hits, h)
	}
	return hits, nil
}

// VectorsOfImage 取某张库图的所有向量（含整图），供"按 ID 搜相似"。
func (r *Reader) VectorsOfImage(imageID string) (vecs [][]float32, hasObjs bool, err error) {
	err = r.withColl(func(coll *zvec.Collection) error {
		it, err := coll.CreateIterator(nil)
		if err != nil {
			return err
		}
		defer it.Close()
		for {
			doc, err := it.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				return err
			}
			if mustStr(doc.GetStringField("image_id")) == imageID {
				v, verr := doc.GetVectorFP32Field(Field)
				if verr == nil && v != nil {
					vecs = append(vecs, v)
					if mustStr(doc.GetStringField("class_name")) != FullClass {
						hasObjs = true
					}
				}
			}
			doc.Destroy()
		}
		return nil
	})
	if err != nil {
		return nil, false, err
	}
	if len(vecs) == 0 {
		return nil, false, fmt.Errorf("库里没有 image_id=%s", imageID)
	}
	return vecs, hasObjs, nil
}

// Count 返回库中文档数。
func (r *Reader) Count() (uint64, error) {
	var st *zvec.CollectionStats
	err := r.withColl(func(coll *zvec.Collection) error {
		var serr error
		st, serr = coll.GetStats()
		return serr
	})
	if err != nil {
		return 0, err
	}
	return st.DocCount, nil
}

// ---- 写端 ----

// WriteHandle 建库写端公共接口（追加 *Writer / 重建 *Rebuilder 实现）。
type WriteHandle interface {
	Insert(rows []Row) error
	Flush() error
	Replace(imageID string, rows []Row) error
	// Commit 收尾：新增库落盘；重建时换库。失败时旧库保持不变（重建）或需重试（追加）。
	Commit() error
	// Close 释放写端/会话（不 Commit 的重建会丢弃旁路集合，旧库不受影响）。
	Close()
}

// Writer 写端（引用计数的共用打开或旁路新建集合）。
type Writer struct {
	cfg   config.Config
	coll  *zvec.Collection
	close func()
}

func (w *Writer) Insert(rows []Row) error                  { return insert(w.coll, rows) }
func (w *Writer) Flush() error                             { return w.coll.Flush() }
func (w *Writer) Replace(imageID string, rows []Row) error { return replace(w.coll, imageID, rows) }

// Commit 追加写：把写入落盘。
func (w *Writer) Commit() error { return w.Flush() }

func (w *Writer) Close() {
	if w.close != nil {
		w.close()
		w.close = nil
	}
	w.coll = nil
}

func acquireShared(cfg config.Config) (*zvec.Collection, error) {
	sharedMu.Lock()
	defer sharedMu.Unlock()
	if sharedColl != nil {
		sharedRef++
		return sharedColl, nil
	}
	deadline := time.Now().Add(3 * time.Second)
	for !writerMu.TryLock() {
		if time.Now().After(deadline) {
			return nil, ErrBuilding
		}
		time.Sleep(20 * time.Millisecond)
	}
	// 本进程的只读检索端会占着 LOCK：先关掉，写打开后查询会复用这个写句柄。
	dropReader()
	coll, err := zvec.Open(config.ZvecPath(), nil)
	writerMu.Unlock()
	if err != nil {
		return nil, fmt.Errorf("打开 zvec 集合失败: %w", err)
	}
	sharedColl = coll
	sharedRef = 1
	return coll, nil
}

func releaseShared() {
	sharedMu.Lock()
	if sharedRef > 0 {
		sharedRef--
	}
	if sharedRef == 0 && sharedColl != nil {
		dropReader() // 先标记检索端失效并等在途查询结束，再关句柄
		sharedColl.Close()
		sharedColl = nil
	}
	sharedMu.Unlock()
}

// BuildWriter 取建库写端：append=true 追加（库不存在则建空库），append=false 清空重建。
func BuildWriter(cfg config.Config, appendMode bool) (WriteHandle, error) {
	if err := Init(); err != nil {
		return nil, err
	}
	buildMu.Lock()
	unlock := func() { buildMu.Unlock() }
	if appendMode {
		exists := true
		if _, err := os.Stat(config.ZvecPath()); os.IsNotExist(err) {
			exists = false
		}
		if err := PreflightBuild(cfg); err != nil {
			unlock()
			return nil, err
		}
		var coll *zvec.Collection
		var err error
		if exists {
			coll, err = acquireShared(cfg)
		} else {
			coll, err = createInitial(cfg)
		}
		if err != nil {
			unlock()
			return nil, err
		}
		return &Writer{cfg: cfg, coll: coll, close: func() { releaseShared(); unlock() }}, nil
	}
	rb, err := newRebuilder(cfg, unlock)
	if err != nil {
		unlock()
		return nil, err
	}
	return rb, nil
}

// createInitial 首建库：建一个空集合并登记为共用写打开（ref=1，由 Writer.Close 释放）。
func createInitial(cfg config.Config) (*zvec.Collection, error) {
	schema, err := newHNSWSchema(cfg)
	if err != nil {
		return nil, err
	}
	defer schema.Destroy()
	writerMu.Lock()
	defer writerMu.Unlock()
	dropReader()
	if err := os.RemoveAll(config.ZvecPath()); err != nil {
		return nil, err
	}
	coll, err := zvec.CreateAndOpen(config.ZvecPath(), schema, nil)
	if err != nil {
		return nil, fmt.Errorf("创建 zvec 集合失败: %w", err)
	}
	sharedMu.Lock()
	sharedColl = coll
	sharedRef = 1
	sharedMu.Unlock()
	return coll, nil
}

// Rebuilder 清空重建：新集合在旁路路径（<zvec>.new-xxx）写入，旧库全程可查。
// Commit 时：manifest 先与集合一起切换（旧 manifest 备份为 .old），再删备份；
// 最坏情况（进程崩溃）只会回退到旧库 + 旧 manifest，不会出现两者不匹配。
type Rebuilder struct {
	cfg       config.Config
	coll      *zvec.Collection
	stage     string
	manifest  string // 正式 manifest 路径
	manifestB string // manifest 备份路径
	unlock    func()
	committed bool
}

// PreflightBuild 建库前探测：库能被本进程以写方式打开（没有其他进程持有）。
// 本进程自己的检索端先关闭（重建期间查询会自动重新打开旧库，不影响可查）。
func PreflightBuild(cfg config.Config) error {
	if _, err := os.Stat(config.ZvecPath()); os.IsNotExist(err) {
		return nil // 还没有库
	}
	writerMu.Lock()
	defer writerMu.Unlock()
	dropReader()
	coll, err := zvec.Open(config.ZvecPath(), nil)
	if err != nil {
		return fmt.Errorf("%w（%v）", ErrBuilding, err)
	}
	return coll.Close()
}

func newRebuilder(cfg config.Config, unlock func()) (*Rebuilder, error) {
	if err := PreflightBuild(cfg); err != nil {
		return nil, err
	}
	schema, err := newHNSWSchema(cfg)
	if err != nil {
		return nil, err
	}
	defer schema.Destroy()
	writerMu.Lock()
	stage := config.ZvecPath() + ".new-" + strconv.FormatInt(time.Now().UnixNano(), 36)
	_ = os.RemoveAll(stage)
	coll, err := zvec.CreateAndOpen(stage, schema, nil)
	writerMu.Unlock()
	if err != nil {
		return nil, fmt.Errorf("创建 zvec 集合失败: %w", err)
	}
	mf := config.ManifestPath()
	return &Rebuilder{cfg: cfg, coll: coll, stage: stage, manifest: mf, manifestB: mf + ".old", unlock: unlock}, nil
}

func (rb *Rebuilder) Insert(rows []Row) error { return insert(rb.coll, rows) }
func (rb *Rebuilder) Flush() error            { return rb.coll.Flush() }
func (rb *Rebuilder) Replace(imageID string, rows []Row) error {
	return replace(rb.coll, imageID, rows)
}

// Commit 结束重建：① 旧 manifest 备份；② 新 manifest 就位（调用方须已写好 .tmp）；
// ③ 换集合到正式路径；④ 删除备份。任一步失败都不会出现「manifest 与集合不匹配」。
func (rb *Rebuilder) Commit() error {
	if rb.committed {
		return nil
	}
	if err := rb.coll.Flush(); err != nil {
		return err
	}
	// 先关闭旁路集合：换名前必须没有任何打开（zvec 只能有一个打开）。
	if err := rb.coll.Close(); err != nil {
		return err
	}
	rb.coll = nil
	writerMu.Lock()
	defer writerMu.Unlock()
	_ = os.RemoveAll(rb.manifestB)
	if b, err := os.ReadFile(rb.manifest); err == nil {
		if err := os.WriteFile(rb.manifestB, b, 0o644); err != nil {
			return fmt.Errorf("备份旧 manifest 失败: %w", err)
		}
	}
	if err := os.Rename(rb.manifest+".tmp", rb.manifest); err != nil {
		_ = os.Rename(rb.manifestB, rb.manifest) // 恢复
		return fmt.Errorf("切换 manifest 失败: %w", err)
	}
	dst := config.ZvecPath()
	old := rb.stage + ".old"
	_ = os.RemoveAll(old)
	if _, err := os.Stat(dst); err == nil {
		// 换库期间禁止本进程新开检索端；先关掉本进程旧句柄再换名。
		swapping.Store(true)
		dropReader()
	}
	moved := false
	if _, err := os.Stat(dst); err == nil {
		if err := movePath(dst, old); err != nil {
			swapping.Store(false)
			_ = os.Rename(rb.manifestB, rb.manifest)
			return fmt.Errorf("挪走旧 zvec 集合失败: %w", err)
		}
		moved = true
	}
	if err := movePath(rb.stage, dst); err != nil {
		if moved {
			_ = movePath(old, dst)
		}
		swapping.Store(false)
		_ = os.Rename(rb.manifestB, rb.manifest)
		return fmt.Errorf("切换 zvec 集合失败: %w", err)
	}
	swapping.Store(false)
	dropReader() // 旧库句柄（数据已挪走）已无，后续查询打开新库
	rb.committed = true
	_ = os.RemoveAll(old) // 在途旧句柄共享 inode，删除只回收空间
	_ = os.RemoveAll(rb.manifestB)
	return nil
}

// Close 释放会话锁。未 Commit 的重建丢弃旁路集合，旧库不受影响。
func (rb *Rebuilder) Close() {
	if rb.coll != nil {
		rb.coll.Close()
		rb.coll = nil
	}
	if !rb.committed {
		_ = os.RemoveAll(rb.stage)
		_ = os.Remove(rb.manifest + ".tmp")
	}
	if rb.unlock != nil {
		rb.unlock()
		rb.unlock = nil
	}
}

// movePath 移动目录/文件：先尝试 rename；overlayfs（Docker 镜像层）里 rename 目录会
// 报 EXDEV（invalid cross-device link），此时退化为「复制 + 删除源」。
func movePath(src, dst string) error {
	err := os.Rename(src, dst)
	if err == nil {
		return nil
	}
	if !errors.Is(err, syscall.EXDEV) {
		return err
	}
	if err := copyTree(src, dst); err != nil {
		_ = os.RemoveAll(dst) // 清掉半成品，源保持不动
		return err
	}
	return os.RemoveAll(src)
}

// copyTree 递归复制普通文件与目录（镜像内的 zvec 集合里没有符号链接）。
func copyTree(src, dst string) error {
	return filepath.WalkDir(src, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(src, p)
		if err != nil {
			return err
		}
		target := filepath.Join(dst, rel)
		if d.IsDir() {
			return os.MkdirAll(target, 0o755)
		}
		in, err := os.Open(p)
		if err != nil {
			return err
		}
		defer in.Close()
		info, err := d.Info()
		if err != nil {
			return err
		}
		out, err := os.OpenFile(target, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, info.Mode().Perm())
		if err != nil {
			return err
		}
		if _, err := io.Copy(out, in); err != nil {
			out.Close()
			return err
		}
		return out.Close()
	})
}

// IsBuilding 同进程内是否正在建库/上传。
func IsBuilding() bool {
	if buildMu.TryLock() {
		buildMu.Unlock()
		return false
	}
	return true
}

// ---- 写操作 ----

func insert(coll *zvec.Collection, rows []Row) error {
	if len(rows) == 0 {
		return nil
	}
	docs := rowsToDocs(rows)
	defer func() {
		for _, d := range docs {
			d.Destroy()
		}
	}()
	if _, err := coll.Upsert(docs); err != nil { // 同主键覆盖：追加建库时无需先删后写
		return fmt.Errorf("写入失败: %w", err)
	}
	return nil
}

// replace 用 rows 覆盖 imageID 的全部文档（目标数变化时清掉多余的旧 _j 文档）。
// 注意 zvec 的两个行为：① 删除后重新「插入」同主键的文档会被静默丢弃，必须用 Upsert；
// ② Delete 之后若 Flush 再 Upsert，同主键也会被丢弃，所以删除与 Upsert 之间不能 Flush。
// 另外目标编号可能前移（如原 3 个目标变 2 个，_1 就是新内容），不能按过滤删除，
// 只能先读出旧文档的 PK，全部按 PK 删除后再统一 Upsert。
func replace(coll *zvec.Collection, imageID string, rows []Row) error {
	it, err := coll.CreateIterator(nil)
	if err != nil {
		return err
	}
	var pks []string
	for {
		doc, err := it.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			it.Close()
			return err
		}
		if mustStr(doc.GetStringField("image_id")) == imageID {
			pks = append(pks, doc.GetPK())
		}
		doc.Destroy()
	}
	it.Close()
	if len(pks) > 0 {
		if _, err := coll.Delete(pks); err != nil {
			return fmt.Errorf("删除旧文档失败: %w", err)
		}
	}
	return insert(coll, rows)
}

func rowsToDocs(rows []Row) []*zvec.Doc {
	docs := make([]*zvec.Doc, 0, len(rows))
	for _, r := range rows {
		d := zvec.NewDoc()
		d.SetPK(r.DocID)
		d.AddStringField("image_id", r.ImageID)
		d.AddStringField("src_name", r.SrcName)
		d.AddStringField("crop_path", r.CropPath)
		d.AddStringField("thumb_path", r.ThumbPath)
		d.AddStringField("class_name", r.ClassName)
		d.AddInt32Field("class_id", int32(r.ClassID))
		d.AddInt32Field("w", int32(r.W))
		d.AddInt32Field("h", int32(r.H))
		d.AddFloatField("score", float32(r.Score))
		d.AddFloatField("x1", float32(r.X1))
		d.AddFloatField("y1", float32(r.Y1))
		d.AddFloatField("x2", float32(r.X2))
		d.AddFloatField("y2", float32(r.Y2))
		d.AddVectorFP32Field(Field, r.Vector)
		docs = append(docs, d)
	}
	return docs
}

func mustStr(s string, err error) string {
	if err != nil {
		return ""
	}
	return s
}

// ResolveMedia 库内保存的是相对 data/ 的路径，还原为绝对路径。
func ResolveMedia(p string) string {
	if filepath.IsAbs(p) {
		return p
	}
	for _, base := range []string{config.DataDir(), config.ROOT()} {
		full := filepath.Join(base, p)
		if _, err := os.Stat(full); err == nil {
			return full
		}
	}
	return filepath.Join(config.DataDir(), p)
}
