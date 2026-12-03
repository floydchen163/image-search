// parity 用 Go 推理导出 JSON（检测框 + CLS 特征），供 scripts/check_parity.py 与 Python 版对比。
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/cxf/image-search-go/internal/config"
	"github.com/cxf/image-search-go/internal/infer"
	"github.com/cxf/image-search-go/internal/vision"
)

func to224(v []float32) [3 * 224 * 224]float32 {
	var out [3 * 224 * 224]float32
	copy(out[:], v)
	return out
}

type objJ struct {
	Cls   string     `json:"cls"`
	Score float64    `json:"score"`
	Box   [4]float64 `json:"box"`
}
type embJ struct {
	Kind string    `json:"kind"`
	Vec  []float32 `json:"vec"`
}
type entry struct {
	Objs []objJ `json:"objs"`
	Embs []embJ `json:"embs"`
}

func main() {
	cfg := config.Load()
	if err := infer.EnsureEnv(cfg.OrtLib); err != nil {
		panic(err)
	}
	samples := config.SamplesDir()
	files := []string{"bus.jpg", "zidane.jpg", "boats.jpg", "airport.jpg"}
	res := map[string]entry{}
	for _, name := range files {
		f := filepath.Join(samples, "native", name)
		rgb, err := vision.LoadRGB(f)
		if err != nil {
			panic(err)
		}
		bgr, _ := vision.LoadBGR(f)
		din := vision.Letterbox(bgr, cfg.DetImgsz)
		objs, err := infer.DetectLetterbox(cfg, din.CHW, din)
		if err != nil {
			panic(err)
		}
		batch := [][3 * 224 * 224]float32{to224(vision.EmbedInput(rgb, cfg.EmbedSize))}
		kinds := []string{"full"}
		for i, o := range objs {
			if i >= 4 {
				break
			}
			crop := vision.Crop(rgb, int(o.Box[0]), int(o.Box[1]), int(o.Box[2]), int(o.Box[3]))
			batch = append(batch, to224(vision.EmbedInput(crop, cfg.EmbedSize)))
			kinds = append(kinds, fmt.Sprintf("obj%d:%s", i, o.ClassName))
		}
		vecs, err := infer.Embed(cfg, batch)
		if err != nil {
			panic(err)
		}
		var e entry
		for _, o := range objs {
			e.Objs = append(e.Objs, objJ{Cls: o.ClassName, Score: o.Score, Box: o.Box})
		}
		for i, v := range vecs {
			e.Embs = append(e.Embs, embJ{Kind: kinds[i], Vec: v})
		}
		res[name] = e
	}
	os.MkdirAll("data", 0o755)
	out, err := os.Create("data/parity_go.json")
	if err != nil {
		panic(err)
	}
	defer out.Close()
	enc := json.NewEncoder(out)
	enc.SetIndent("", " ")
	if err := enc.Encode(res); err != nil {
		panic(err)
	}
	fmt.Println("ok -> data/parity_go.json")
}
