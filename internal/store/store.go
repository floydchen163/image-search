// Package store zvec 向量库封装：
// 每个检测目标一条向量（+整图一条），主键 doc_id，标量字段记录图片/目标元信息。
package store

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"

	zvec "github.com/zvec-ai/zvec-go"

	"github.com/cxf/image-search-go/internal/config"
)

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
	strFields := []string{"image_id", "src_name", "crop_path", "thumb_path", "class_name"}
	for _, f := range strFields {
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

// Writer 建库写端（写独占）。
type Writer struct {
	cfg  config.Config
	coll *zvec.Collection
}

func Create(cfg config.Config) (*Writer, error) {
	if err := Init(); err != nil {
		return nil, err
	}
	if err := os.RemoveAll(config.ZvecPath()); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(config.ZvecPath()), 0o755); err != nil {
		return nil, err
	}
	schema, err := newSchema()
	if err != nil {
		return nil, err
	}
	defer schema.Destroy()
	hnsw, err := zvec.NewHNSWIndexParams(zvec.MetricTypeCosine, cfg.HnswM, cfg.HnswEfConstruct)
	if err != nil {
		return nil, err
	}
	if vf := schema.GetField(Field); vf != nil {
		if err := vf.SetIndexParams(hnsw); err != nil {
			return nil, err
		}
	}
	coll, err := zvec.CreateAndOpen(config.ZvecPath(), schema, nil)
	if err != nil {
		return nil, fmt.Errorf("创建 zvec 集合失败: %w", err)
	}
	return &Writer{cfg: cfg, coll: coll}, nil
}

// OpenWriter 打开已有集合用于追加写。
func OpenWriter(cfg config.Config) (*Writer, error) {
	if err := Init(); err != nil {
		return nil, err
	}
	coll, err := zvec.Open(config.ZvecPath(), nil)
	if err != nil {
		return nil, fmt.Errorf("打开 zvec 集合失败: %w", err)
	}
	return &Writer{cfg: cfg, coll: coll}, nil
}

func (w *Writer) Insert(rows []Row) error {
	if len(rows) == 0 {
		return nil
	}
	docs := rowsToDocs(rows)
	_, err := w.coll.Upsert(docs) // 同主键覆盖：追加建库时无需先删后写
	for _, d := range docs {
		d.Destroy()
	}
	if err != nil {
		return fmt.Errorf("写入失败: %w", err)
	}
	return nil
}

// Replace 用 rows 覆盖 imageID 的全部文档（目标数变化时清掉多余的旧 _j 文档）。
// 注意 zvec 的两个行为：① 删除后重新「插入」同主键的文档会被静默丢弃，必须用 Upsert；
// ② Delete 之后若 Flush 再 Upsert，同主键也会被丢弃，所以删除与 Upsert 之间不能 Flush。
// 另外目标编号可能前移（如原 3 个目标变 2 个，_1 就是新内容），不能按过滤删除，
// 只能先读出旧文档的 PK，全部按 PK 删除后再统一 Upsert。
func (w *Writer) Replace(imageID string, rows []Row) error {
	pks, err := w.docPKs(imageID)
	if err != nil {
		return err
	}
	return w.ReplacePKs(pks, rows)
}

// ReplacePKs 删除 pks 后写入 rows（rows 中可含部分相同主键，用 Upsert 覆盖）。见 Replace 的说明。
func (w *Writer) ReplacePKs(pks []string, rows []Row) error {
	if len(pks) == 0 {
		return w.Insert(rows)
	}
	if err := w.DeletePKs(pks); err != nil {
		return err
	}
	return w.Insert(rows)
}

// DeletePKs 按主键删除（必须用 Delete，不能 DeleteByFilter：删除会持久化到 idmap，
// 之后 DeleteByFilter 删不掉这些主键，Flush 后再 Upsert 同主键会被丢弃）。
func (w *Writer) DeletePKs(pks []string) error {
	if len(pks) == 0 {
		return nil
	}
	if _, err := w.coll.Delete(pks); err != nil {
		return fmt.Errorf("删除旧文档失败: %w", err)
	}
	return nil
}

func (w *Writer) docPKs(imageID string) ([]string, error) {
	it, err := w.coll.CreateIterator(nil)
	if err != nil {
		return nil, err
	}
	defer it.Close()
	var pks []string
	for {
		doc, err := it.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if mustStr(doc.GetStringField("image_id")) == imageID {
			pks = append(pks, doc.GetPK())
		}
		doc.Destroy()
	}
	return pks, nil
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

func (w *Writer) Flush() error { return w.coll.Flush() }

func (w *Writer) Close() {
	if w.coll != nil {
		w.coll.Close()
		w.coll = nil
	}
}

// Reader 只读检索端（可多进程同时打开）。
type Reader struct {
	cfg  config.Config
	coll *zvec.Collection
}

func Open(cfg config.Config) (*Reader, error) {
	if err := Init(); err != nil {
		return nil, err
	}
	opts := zvec.NewCollectionOptions()
	opts.SetReadOnly(true)
	coll, err := zvec.Open(config.ZvecPath(), opts)
	opts.Destroy()
	if err != nil {
		return nil, fmt.Errorf("打开 zvec 集合失败: %w", err)
	}
	return &Reader{cfg: cfg, coll: coll}, nil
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
	docs, err := r.coll.Query(q)
	q.Destroy()
	if err != nil {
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
	it, err := r.coll.CreateIterator(nil)
	if err != nil {
		return nil, false, err
	}
	defer it.Close()
	for {
		doc, err := it.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, false, err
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
	if len(vecs) == 0 {
		return nil, false, fmt.Errorf("库里没有 image_id=%s", imageID)
	}
	return vecs, hasObjs, nil
}

func (r *Reader) Close() {
	if r.coll != nil {
		r.coll.Close()
		r.coll = nil
	}
}

func mustStr(s string, err error) string {
	if err != nil {
		return ""
	}
	return s
}

// Count 返回库中文档数。
func (r *Reader) Count() (uint64, error) {
	st, err := r.coll.GetStats()
	if err != nil {
		return 0, err
	}
	return st.DocCount, nil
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

// DeleteByDocID 删除某张图的所有文档（目标向量 doc_id=imageID_j 与整图 imageID_full）。
// 注意 zvec 的 filter 只支持单等号。
func (w *Writer) DeleteByDocID(imageID string) error {
	filter := fmt.Sprintf("image_id = '%s'", imageID)
	if err := w.coll.DeleteByFilter(filter); err != nil {
		return fmt.Errorf("删除旧文档失败: %w", err)
	}
	return nil
}
