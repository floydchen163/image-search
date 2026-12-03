// imgsrch 命令行入口：build 建库 / search 搜索 / info 查看。
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strings"

	"github.com/cxf/image-search-go/internal/buildpipe"
	"github.com/cxf/image-search-go/internal/config"
	"github.com/cxf/image-search-go/internal/engine"
	"github.com/cxf/image-search-go/internal/infer"
	"github.com/cxf/image-search-go/internal/store"
	"github.com/cxf/image-search-go/internal/vision"
)

func usage() {
	fmt.Println("用法: imgsrch {build [图片/目录...] [--append] | search <图片> [--ids ID] [--topk N] [--json] | info}")
	os.Exit(1)
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	cfg := config.Load()
	switch os.Args[1] {
	case "build":
		cmdBuild(cfg, os.Args[2:])
	case "search":
		cmdSearch(cfg, os.Args[2:])
	case "info":
		cmdInfo(cfg)
	case "upload":
		cmdUpload(cfg, os.Args[2:])
	case "eval":
		cmdEval(cfg, os.Args[2:])
	default:
		usage()
	}
}

func cmdBuild(cfg config.Config, args []string) {
	fs := flag.NewFlagSet("build", flag.ExitOnError)
	appendMode := fs.Bool("append", false, "追加到已有库")
	fs.Parse(args)
	sum, err := buildpipe.Run(cfg, buildpipe.Options{Inputs: fs.Args(), Append: *appendMode},
		func(done, total, vectors int, elapsed float64) {
			fmt.Printf("  %d/%d 张，%d 个向量，%.1fs\n", done, total, vectors, elapsed)
		})
	if err != nil {
		fmt.Fprintln(os.Stderr, "建库失败:", err)
		if errors.Is(err, store.ErrBuilding) {
			fmt.Fprintln(os.Stderr, "  提示：命令行建库需要独占写打开；imgsrch-web 正在查询时无法同时建库。")
			fmt.Fprintln(os.Stderr, "        可在网页左侧「建库」里建库（与查询共享同一打开，建库期间查询照常可用），")
			fmt.Fprintln(os.Stderr, "        或先停止 imgsrch-web 再运行命令行建库。")
		}
		os.Exit(1)
	}
	b, _ := json.Marshal(sum)
	fmt.Println("建库完成：", string(b))
	if sum.Skipped > 0 {
		fmt.Printf("  已跳过 %d 张与库内内容相同的图片（未重复提取/存储特征）：%s\n",
			sum.Skipped, strings.Join(sum.SkippedNames, ", "))
	}
}

func cmdSearch(cfg config.Config, args []string) {
	fs := flag.NewFlagSet("search", flag.ExitOnError)
	ids := fs.String("ids", "", "按库内图片 ID 检索（排除自身）")
	topk := fs.Int("topk", 12, "返回条数")
	asJSON := fs.Bool("json", false, "JSON 输出")
	fs.Parse(reorderFlags(fs, args))

	s, err := engine.NewSearcher(cfg)
	if err != nil {
		fail(err)
	}
	defer s.Close()

	var results []engine.Result
	if *ids != "" {
		results, err = s.SearchByID(*ids, *topk, "")
	} else {
		if fs.NArg() == 0 {
			usage()
		}
		img, e := vision.LoadRGB(fs.Arg(0))
		if e != nil {
			fail(e)
		}
		results, err = s.SearchImage(img, *topk, "")
	}
	if err != nil {
		fail(err)
	}
	if len(results) > *topk {
		results = results[:*topk]
	}
	if *asJSON {
		b, _ := json.MarshalIndent(results, "", "  ")
		fmt.Println(string(b))
		return
	}
	for i, r := range results {
		fmt.Printf("%2d. score=%.4f  sim=%.4f  %s  cls=%s  %s\n",
			i+1, r.Score, r.BestSim, r.ImageID, r.ClassName, r.ThumbPath)
	}
}

// cmdInfo 查看库信息。Web 服务持有库时不等锁、不让健康检查失败：
// 图片数始终来自 manifest，向量数在库可打开时给出，否则标记为 null。
func cmdInfo(cfg config.Config) {
	m := buildpipe.LoadManifest()
	out := map[string]any{
		"zvec_path": config.ZvecPath(),
		"docs":      nil,
		"images":    len(m),
	}
	rd, err := store.TryOpen(cfg)
	if err == nil {
		if n, cerr := rd.Count(); cerr == nil {
			out["docs"] = n
		}
		rd.Close()
	}
	if _, e := os.Stat(config.ManifestPath()); os.IsNotExist(e) && len(m) == 0 {
		b, _ := json.MarshalIndent(out, "", "  ")
		fmt.Println(string(b))
		fmt.Fprintln(os.Stderr, "错误: 向量库不存在，请先建库（imgsrch build）")
		os.Exit(1)
	}
	b, _ := json.MarshalIndent(out, "", "  ")
	fmt.Println(string(b))
}

// cmdEval 检索自检：查询变体应命中对应库图；库图裁出目标作为查询应命中母图。
func cmdEval(cfg config.Config, args []string) {
	s, err := engine.NewSearcher(cfg)
	if err != nil {
		fail(err)
	}
	defer s.Close()

	nameToID := map[string]string{}
	for _, m := range buildpipe.LoadManifest() {
		nameToID[m.SrcName] = m.ImageID
	}
	queries, _ := os.ReadDir(config.SamplesDir() + "/query")
	top1 := 0
	n := 0
	for _, q := range queries {
		name := q.Name()
		if strings.ToLower(name[len(name)-4:]) != ".jpg" {
			continue
		}
		stem := name[:strings.LastIndex(name, "_")]
		expected := nameToID[stem+".jpg"]
		img, err := vision.LoadRGB(config.SamplesDir() + "/query/" + name)
		if err != nil {
			continue
		}
		res, err := s.SearchImage(img, 50, "")
		if err != nil {
			fail(err)
		}
		rank := 0
		for i, r := range res {
			if r.ImageID == expected {
				rank = i + 1
				break
			}
		}
		n++
		if rank == 1 {
			top1++
		}
		fmt.Printf("%-28s -> rank=%d  (期望 %s)\n", name, rank, stem+".jpg")
	}
	fmt.Printf("\n变体查询 Top-1: %d/%d\n", top1, n)

	// 目标裁图检索：把库图里最大目标裁出来作为查询，期望命中母图 Top-3
	nativeDir := config.SamplesDir() + "/native"
	files, _ := os.ReadDir(nativeDir)
	step := len(files)/15 + 1
	hit3, tested := 0, 0
	for i := 0; i < len(files); i += step {
		name := files[i].Name()
		if !strings.HasSuffix(strings.ToLower(name), ".jpg") {
			continue
		}
		img, err := vision.LoadRGB(nativeDir + "/" + name)
		if err != nil {
			continue
		}
		bgr := swapRB(img)
		din := vision.Letterbox(bgr, cfg.DetImgsz)
		objs, err := infer.DetectLetterbox(cfg, din.CHW, din)
		if err != nil || len(objs) == 0 {
			continue
		}
		crop := vision.Crop(img, int(objs[0].Box[0]), int(objs[0].Box[1]), int(objs[0].Box[2]), int(objs[0].Box[3]))
		res, err := s.SearchImage(crop, 5, "")
		if err != nil {
			continue
		}
		tested++
		expected := nameToID[name]
		rank := 0
		for k, r := range res {
			if r.ImageID == expected {
				rank = k + 1
				break
			}
		}
		if rank >= 1 && rank <= 3 {
			hit3++
		}
		fmt.Printf("  [crop] %-18s 最大目标=%-12s 母图排名=%d\n", name, objs[0].ClassName, rank)
	}
	fmt.Printf("目标裁图查询 Top-3: %d/%d\n", hit3, tested)
}

// reorderFlags 把 --flag 提到位置参数前（Go flag 包遇到首个非 flag 就停止解析）。
func reorderFlags(fs *flag.FlagSet, args []string) []string {
	var flags, positional []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			name := strings.TrimLeft(a, "-")
			if eq := strings.Index(name, "="); eq >= 0 {
				continue
			}
			if f := fs.Lookup(name); f != nil {
				if _, ok := f.Value.(interface{ IsBoolFlag() bool }); !ok && i+1 < len(args) {
					i++
					flags = append(flags, args[i])
				}
			}
		} else {
			positional = append(positional, a)
		}
	}
	return append(flags, positional...)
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

func fail(err error) {
	fmt.Fprintln(os.Stderr, "错误:", err)
	os.Exit(1)
}

// cmdUpload 把图片复制到 data/uploads 后追加进库（image_id 基于内容哈希，便于长期追踪）。
func cmdUpload(cfg config.Config, args []string) {
	if len(args) == 0 {
		usage()
	}
	uploadDir := filepath.Join(config.DataDir(), "uploads")
	var imgs []buildpipe.UploadImage
	for _, p := range args {
		data, err := os.ReadFile(p)
		if err != nil {
			fail(err)
		}
		imgs = append(imgs, buildpipe.UploadImage{Name: filepath.Base(p), Data: data})
	}
	createIfMissing := len(buildpipe.LoadManifest()) == 0
	sum, err := buildpipe.ProcessUploads(cfg, imgs, uploadDir, true, createIfMissing,
		func(done, total, vectors int, elapsed float64) {
			fmt.Printf("  %d/%d 张，%d 个向量，%.1fs\n", done, total, vectors, elapsed)
		})
	if err != nil {
		fail(err)
	}
	b, _ := json.Marshal(sum)
	fmt.Println("入库完成：", string(b))
	if sum.Skipped > 0 {
		fmt.Printf("  已跳过 %d 张与库内内容相同的图片（未重复提取/存储特征）：%s\n",
			sum.Skipped, strings.Join(sum.SkippedNames, ", "))
	}
}
