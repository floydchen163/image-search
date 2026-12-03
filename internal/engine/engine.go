// Package engine 多目标融合检索（对应 Python 版 search.py / byid.py）。
package engine

import (
	"image"
	"math"
	"sort"

	"github.com/cxf/image-search-go/internal/config"
	"github.com/cxf/image-search-go/internal/infer"
	"github.com/cxf/image-search-go/internal/store"
	"github.com/cxf/image-search-go/internal/vision"
)

// QueryVec 一个查询向量及其权重。
type QueryVec struct {
	Vec    []float32
	Weight float64
}

// Result 图片级结果。
type Result struct {
	ImageID   string     `json:"image_id"`
	Score     float64    `json:"score"`    // 融合加权总分（仅供展示，topk 过小时会偏低）
	BestSim   float64    `json:"best_sim"` // 最高相似度，结果排序依据
	ClassName string     `json:"class_name"`
	ThumbPath string     `json:"thumb_path"`
	CropPath  string     `json:"crop_path"`
	Box       [4]float64 `json:"box"`
	NHits     int        `json:"n_hits"`
}

// Searcher 检索器（只读）。
type Searcher struct {
	cfg config.Config
	rd  *store.Reader
}

func NewSearcher(cfg config.Config) (*Searcher, error) {
	if err := infer.EnsureEnv(cfg.OrtLib); err != nil {
		return nil, err
	}
	rd, err := store.Open(cfg)
	if err != nil {
		return nil, err
	}
	return &Searcher{cfg: cfg, rd: rd}, nil
}

func (s *Searcher) Close() { s.rd.Close() }

// SearchImage 以一张图检索相似图片。
func (s *Searcher) SearchImage(img *image.NRGBA, topk int, filter string) ([]Result, error) {
	bgr := channelSwap(img)
	din := vision.Letterbox(bgr, s.cfg.DetImgsz)
	objs, err := infer.DetectLetterbox(s.cfg, din.CHW, din)
	if err != nil {
		return nil, err
	}

	var realObjs []infer.Obj
	for _, o := range objs {
		if o.ClassName != store.FullClass {
			realObjs = append(realObjs, o)
		}
	}
	var queries []QueryVec
	fullWeight := 1.0
	if len(realObjs) > 0 {
		fullWeight = s.cfg.QueryFull
		batches := make([][3 * 224 * 224]float32, 0, len(realObjs))
		for _, o := range realObjs {
			crop := cropWithPad(img, o.Box, 0.05)
			batches = append(batches, to224(vision.EmbedInput(crop, s.cfg.EmbedSize)))
		}
		vecs, err := infer.Embed(s.cfg, batches)
		if err != nil {
			return nil, err
		}
		ws := objectWeights(vecs, 1-fullWeight, s.cfg.QuerySingle, s.cfg.QueryMass)
		for i := range vecs {
			queries = append(queries, QueryVec{Vec: vecs[i], Weight: ws[i]})
		}
	}
	fullVec, err := infer.Embed(s.cfg, [][3 * 224 * 224]float32{to224(vision.EmbedInput(img, s.cfg.EmbedSize))})
	if err != nil {
		return nil, err
	}
	queries = append(queries, QueryVec{Vec: fullVec[0], Weight: fullWeight})
	return s.searchQueries(queries, topk, filter)
}

// SearchByID 按库内图片 ID 检索（排除自身）。
func (s *Searcher) SearchByID(imageID string, topk int, filter string) ([]Result, error) {
	vecs, hasObjs, err := s.rd.VectorsOfImage(imageID)
	if err != nil {
		return nil, err
	}
	fullWeight := 1.0
	if hasObjs {
		fullWeight = s.cfg.QueryFull
	}
	var objVecs [][]float32
	var full []float32
	for _, v := range vecs {
		full = v // VectorsOfImage 顺序：目标在前、整图在后
	}
	if hasObjs && len(vecs) > 0 {
		objVecs = vecs[:len(vecs)-1]
		full = vecs[len(vecs)-1]
	}
	var queries []QueryVec
	if len(objVecs) > 0 {
		ws := objectWeights(objVecs, 1-fullWeight, s.cfg.QuerySingle, s.cfg.QueryMass)
		for i := range objVecs {
			queries = append(queries, QueryVec{Vec: objVecs[i], Weight: ws[i]})
		}
	}
	queries = append(queries, QueryVec{Vec: full, Weight: fullWeight})

	results, err := s.searchQueries(queries, topk+16, filter)
	if err != nil {
		return nil, err
	}
	out := results[:0]
	for _, r := range results {
		if r.ImageID != imageID {
			out = append(out, r)
		}
	}
	if len(out) > topk {
		out = out[:topk]
	}
	return out, nil
}

// objectWeights 多目标权重：单目标均分 + 中心性 softmax 加权（再归一化到 total）。
func objectWeights(vecs [][]float32, total, wSingle, wMass float64) []float64 {
	n := len(vecs)
	w := make([]float64, n)
	for i := range w {
		w[i] = wSingle / float64(n)
	}
	if n > 1 && wMass > 0 {
		cent := make([]float64, store.Dim)
		for _, v := range vecs {
			for k := 0; k < store.Dim && k < len(v); k++ {
				cent[k] += float64(v[k])
			}
		}
		var norm float64
		for k := range cent {
			norm += cent[k] * cent[k]
		}
		norm = math.Sqrt(norm) + 1e-12
		z := make([]float64, n)
		zmax := math.Inf(-1)
		for i, v := range vecs {
			var dot float64
			for k := 0; k < store.Dim && k < len(v); k++ {
				dot += float64(v[k]) * cent[k]
			}
			z[i] = (dot / norm) / 0.1
			if z[i] > zmax {
				zmax = z[i]
			}
		}
		var sum float64
		for i := range z {
			z[i] = math.Exp(z[i] - zmax)
			sum += z[i]
		}
		for i := range w {
			w[i] += wMass * z[i] / sum
		}
	}
	var s float64
	for _, x := range w {
		s += x
	}
	for i := range w {
		w[i] = w[i] / s * total
	}
	return w
}

// searchQueries 对每个查询向量检索，按图片聚合。
// 结果按 BestSim（任一查询向量与图片的最高相似度）排序：topk 只影响候选池大小，
// 最相似的图即使排不进某个查询向量的窄候选池，也会被其他查询向量召回，
// 因此 topk=1 返回的就是大 topk 排序后的第一名。
func (s *Searcher) searchQueries(queries []QueryVec, topk int, filter string) ([]Result, error) {
	// HNSW 的 topk 越大召回越准，窄候选池会漏掉近邻；候选池至少 512 条（不超过库规模），topk 大时按 topk 放大。
	nDocs, _ := s.rd.Count()
	cand := topk * 20
	if cand < 512 {
		cand = 512
	}
	if nDocs > 0 && int(nDocs) < cand {
		cand = int(nDocs)
	}
	agg := map[string]*Result{}
	for _, q := range queries {
		hits, err := s.rd.Search(q.Vec, cand, filter)
		if err != nil {
			return nil, err
		}
		perImage := map[string]int{}
		for _, h := range hits {
			if perImage[h.ImageID] >= s.cfg.PerImageObjs {
				continue
			}
			perImage[h.ImageID]++
			sim := 1.0 - float64(h.Score) // zvec 返回余弦距离
			r, ok := agg[h.ImageID]
			if !ok {
				r = &Result{ImageID: h.ImageID, BestSim: -1}
				agg[h.ImageID] = r
			}
			r.Score += q.Weight * sim
			r.NHits++
			if sim > r.BestSim {
				r.BestSim = sim
				r.ClassName = h.ClassName
				r.ThumbPath = store.ResolveMedia(h.ThumbPath)
				r.CropPath = store.ResolveMedia(h.CropPath)
				r.Box = h.Box
			}
		}
	}
	results := make([]Result, 0, len(agg))
	for _, r := range agg {
		results = append(results, *r)
	}
	sort.Slice(results, func(i, j int) bool {
		if results[i].BestSim != results[j].BestSim {
			return results[i].BestSim > results[j].BestSim
		}
		return results[i].Score > results[j].Score // 相似度相同（如库内图片自身）时用总分决胜
	})
	for i := range results {
		results[i].Score = math.Round(results[i].Score*1e6) / 1e6
		results[i].BestSim = math.Round(results[i].BestSim*1e6) / 1e6
	}
	return results, nil
}

// ---------- 小工具 ----------

func to224(v []float32) [3 * 224 * 224]float32 {
	var out [3 * 224 * 224]float32
	copy(out[:], v)
	return out
}

// channelSwap 返回 R/B 互换的新图（RGB -> BGR）。
func channelSwap(img *image.NRGBA) *image.NRGBA {
	b := img.Bounds()
	out := image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	copy(out.Pix, img.Pix)
	for i := 0; i < len(out.Pix); i += 4 {
		out.Pix[i], out.Pix[i+2] = out.Pix[i+2], out.Pix[i]
	}
	return out
}

// cropWithPad 在目标框外扩 pad 比例后裁剪。
func cropWithPad(img *image.NRGBA, box [4]float64, pad float64) *image.NRGBA {
	w := box[2] - box[0]
	h := box[3] - box[1]
	return vision.Crop(img,
		int(box[0]-pad*w), int(box[1]-pad*h),
		int(box[2]+pad*w), int(box[3]+pad*h))
}
