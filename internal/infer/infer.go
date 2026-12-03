// Package infer 封装 onnxruntime 会话（YOLO 检测、DINOv3 特征），进程内单例懒加载。
package infer

import (
	"crypto/sha1"
	"encoding/hex"
	"fmt"
	"math"
	"sort"
	"sync"

	ort "github.com/yalue/onnxruntime_go"

	"github.com/cxf/image-search-go/internal/config"
	"github.com/cxf/image-search-go/internal/vision"
)

var (
	initOnce sync.Once
	initErr  error
)

func EnsureEnv(lib string) error {
	initOnce.Do(func() {
		ort.SetSharedLibraryPath(lib)
		initErr = ort.InitializeEnvironment()
	})
	return initErr
}

// ---------- ONNX 会话（单例） ----------

var (
	mu      sync.Mutex
	yoloSes *ort.DynamicAdvancedSession
	dinoSes *ort.DynamicAdvancedSession
)

func yoloSession(cfg config.Config) (*ort.DynamicAdvancedSession, error) {
	mu.Lock()
	defer mu.Unlock()
	if yoloSes != nil {
		return yoloSes, nil
	}
	s, err := ort.NewDynamicAdvancedSession(config.YoloONNX(),
		[]string{"images"}, []string{"output0"}, nil)
	if err != nil {
		return nil, fmt.Errorf("加载 YOLO ONNX 失败: %w", err)
	}
	yoloSes = s
	return s, nil
}

func dinoSession(cfg config.Config) (*ort.DynamicAdvancedSession, error) {
	mu.Lock()
	defer mu.Unlock()
	if dinoSes != nil {
		return dinoSes, nil
	}
	s, err := ort.NewDynamicAdvancedSession(config.DinoONNX(),
		[]string{"pixel_values"}, []string{"cls_emb"}, nil)
	if err != nil {
		return nil, fmt.Errorf("加载 DINOv3 ONNX 失败: %w", err)
	}
	dinoSes = s
	return s, nil
}

func run(s *ort.DynamicAdvancedSession, input *ort.Tensor[float32], outShape ort.Shape) (*ort.Tensor[float32], error) {
	out, err := ort.NewEmptyTensor[float32](outShape)
	if err != nil {
		return nil, err
	}
	if err := s.Run([]ort.Value{input}, []ort.Value{out}); err != nil {
		out.Destroy()
		return nil, err
	}
	return out, nil
}

// ---------- DINOv3 特征 ----------

const DinoDim = 384

// Embed 对预处理好的批次 [N,3,224,224]（CHW，已归一化）提 CLS 特征并 L2 归一化。
func Embed(cfg config.Config, batch [][3 * 224 * 224]float32) ([][]float32, error) {
	n := len(batch)
	if n == 0 {
		return nil, nil
	}
	s, err := dinoSession(cfg)
	if err != nil {
		return nil, err
	}
	flat := make([]float32, 0, n*3*cfg.EmbedSize*cfg.EmbedSize)
	for i := range batch {
		flat = append(flat, batch[i][:]...)
	}
	in, err := ort.NewTensor(ort.NewShape(int64(n), 3, int64(cfg.EmbedSize), int64(cfg.EmbedSize)), flat)
	if err != nil {
		return nil, err
	}
	defer in.Destroy()
	out, err := run(s, in, ort.NewShape(int64(n), DinoDim))
	if err != nil {
		return nil, err
	}
	defer out.Destroy()
	data := out.GetData()
	res := make([][]float32, n)
	for i := 0; i < n; i++ {
		v := data[i*DinoDim : (i+1)*DinoDim]
		res[i] = L2Norm(v)
	}
	return res, nil
}

// L2Norm 返回归一化后的副本。
func L2Norm(v []float32) []float32 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	n := math.Sqrt(s) + 1e-12
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(float64(x) / n)
	}
	return out
}

// ---------- YOLO 检测 ----------

// Obj 一个检测目标（原图坐标系）。
type Obj struct {
	Box       [4]float64 // x1,y1,x2,y2
	Score     float64    // -1 表示整图回退
	ClassID   int
	ClassName string
}

type letterboxInfo struct {
	scale      float64
	padX, padY float64
	origW      int
	origH      int
}

// DetectLetterbox 对预处理好的 letterbox 输入图（CHW [3,H,W]，RGB/255）做检测。
func DetectLetterbox(cfg config.Config, letterbox []float32, din vision.DetectInput) ([]Obj, error) {
	yoloIn := cfg.DetImgsz
	info := letterboxInfo{scale: din.Scale, padX: din.PadX, padY: din.PadY, origW: din.W, origH: din.H}
	if len(letterbox) == 0 {
		return nil, nil
	}
	s, err := yoloSession(cfg)
	if err != nil {
		return nil, err
	}
	n := 1
	inT, err := ort.NewTensor(ort.NewShape(int64(n), 3, int64(yoloIn), int64(yoloIn)), letterbox)
	if err != nil {
		return nil, err
	}
	defer inT.Destroy()
	// YOLO11 输出 [1, 84, 8400]
	out, err := run(s, inT, ort.NewShape(int64(n), 84, 8400))
	if err != nil {
		return nil, err
	}
	defer out.Destroy()
	data := out.GetData()

	objs := make([]Obj, 0, 16)
	for ni := 0; ni < n; ni++ {
		base := ni * 84 * 8400
		for a := 0; a < 8400; a++ {
			best, bestC := 0.0, 0
			for c := 0; c < 80; c++ {
				sc := data[base+(4+c)*8400+a]
				if float64(sc) > best {
					best, bestC = float64(sc), c
				}
			}
			if best < cfg.DetConf {
				continue
			}
			cx := float64(data[base+0*8400+a])
			cy := float64(data[base+1*8400+a])
			w := float64(data[base+2*8400+a])
			h := float64(data[base+3*8400+a])
			// 从 letterbox 坐标还原到原图坐标
			x1 := (cx - w/2 - info.padX) / info.scale
			y1 := (cy - h/2 - info.padY) / info.scale
			x2 := (cx + w/2 - info.padX) / info.scale
			y2 := (cy + h/2 - info.padY) / info.scale
			x1 = clamp(x1, 0, float64(info.origW))
			y1 = clamp(y1, 0, float64(info.origH))
			x2 = clamp(x2, 0, float64(info.origW))
			y2 = clamp(y2, 0, float64(info.origH))
			if x2-x1 < cfg.DetMinSide || y2-y1 < cfg.DetMinSide {
				continue
			}
			objs = append(objs, Obj{Box: [4]float64{x1, y1, x2, y2}, Score: best, ClassID: bestC, ClassName: CocoNames[bestC]})
		}
	}
	objs = nms(objs, 0.45)
	sort.Slice(objs, func(i, j int) bool {
		ai := (objs[i].Box[2] - objs[i].Box[0]) * (objs[i].Box[3] - objs[i].Box[1])
		aj := (objs[j].Box[2] - objs[j].Box[0]) * (objs[j].Box[3] - objs[j].Box[1])
		return ai > aj
	})
	if len(objs) > cfg.MaxBoxes {
		objs = objs[:cfg.MaxBoxes]
	}
	return objs, nil
}

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func iou(a, b [4]float64) float64 {
	x1 := math.Max(a[0], b[0])
	y1 := math.Max(a[1], b[1])
	x2 := math.Min(a[2], b[2])
	y2 := math.Min(a[3], b[3])
	w := math.Max(0, x2-x1)
	h := math.Max(0, y2-y1)
	inter := w * h
	areaA := (a[2] - a[0]) * (a[3] - a[1])
	areaB := (b[2] - b[0]) * (b[3] - b[1])
	u := areaA + areaB - inter
	if u <= 0 {
		return 0
	}
	return inter / u
}

// nms 按类别做非极大值抑制。
func nms(objs []Obj, thr float64) []Obj {
	sort.Slice(objs, func(i, j int) bool { return objs[i].Score > objs[j].Score })
	keep := make([]Obj, 0, len(objs))
	for _, o := range objs {
		drop := false
		for _, k := range keep {
			if k.ClassID == o.ClassID && iou(k.Box, o.Box) > thr {
				drop = true
				break
			}
		}
		if !drop {
			keep = append(keep, o)
		}
	}
	return keep
}

// HashID 由路径生成稳定短 ID（与 Python 版一致的思路）。
func HashID(path string) string {
	h := sha1.Sum([]byte(path))
	return hex.EncodeToString(h[:])[:16]
}
