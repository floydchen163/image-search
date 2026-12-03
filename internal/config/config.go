// Package config 集中路径与超参（均可用环境变量覆盖）。
package config

import (
	"os"
	"path/filepath"
	"strconv"
)

func getenv(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func getenvFloat(k string, def float64) float64 {
	if v, err := strconv.ParseFloat(os.Getenv(k), 64); err == nil {
		return v
	}
	return def
}

func getenvInt(k string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(k)); err == nil {
		return v
	}
	return def
}

// ROOT 项目根目录（默认当前工作目录，也可用 IMGSRCH_GO_ROOT 指定）。
func ROOT() string {
	if v := os.Getenv("IMGSRCH_GO_ROOT"); v != "" {
		return v
	}
	wd, _ := os.Getwd()
	return wd
}

func DataDir() string      { return getenv("IMGSRCH_GO_DATA", filepath.Join(ROOT(), "data")) }
func ModelsDir() string {
	if v := os.Getenv("IMGSRCH_GO_MODELS"); v != "" {
		return v
	}
	return filepath.Join(ROOT(), "models")
}
func BuildDir() string     { return filepath.Join(DataDir(), "build") }
func ThumbsDir() string    { return filepath.Join(BuildDir(), "thumbnails") }
func CropsDir() string     { return filepath.Join(BuildDir(), "crops") }
func ZvecPath() string     { return filepath.Join(BuildDir(), "zvec") }
func ManifestPath() string { return filepath.Join(BuildDir(), "manifest.json") }

func DinoONNX() string { return getenv("DINO_ONNX", filepath.Join(ModelsDir(), "dinov3-vits16.onnx")) }
func YoloONNX() string { return getenv("YOLO_ONNX", filepath.Join(ModelsDir(), "yolo11n.onnx")) }

// SamplesDir 优先用项目下 data/samples（镜像内置），否则复用 Python 版的样例图。
func SamplesDir() string {
	if v := os.Getenv("IMGSRCH_GO_SAMPLES"); v != "" {
		return v
	}
	local := filepath.Join(ROOT(), "data", "samples")
	if st, err := os.Stat(local); err == nil && st.IsDir() {
		return local
	}
	return filepath.Join(ROOT(), "..", "image-search", "data", "samples")
}

func DefaultBuildInput() string { return filepath.Join(SamplesDir(), "native") }

// Config 检测/检索超参
type Config struct {
	OrtLib string
	// 检测
	DetConf    float64
	DetImgsz   int
	DetMinSide float64
	MaxBoxes   int
	// 特征
	EmbedSize int
	// 检索
	PerImageObjs    int
	QuerySingle     float64
	QueryMass       float64
	QueryFull       float64
	HnswM           int
	HnswEfConstruct int
	HnswEfSearch    int
}

func Load() Config {
	return Config{
		OrtLib:          getenv("ORT_LIB", filepath.Join(ROOT(), "lib", "ort", "lib", "libonnxruntime.so")),
		DetConf:         getenvFloat("IMGSRCH_DET_CONF", 0.25),
		DetImgsz:        getenvInt("IMGSRCH_DET_IMGSZ", 640),
		DetMinSide:      getenvFloat("IMGSRCH_DET_MIN_SIDE", 24),
		MaxBoxes:        getenvInt("IMGSRCH_MAX_BOXES", 8),
		EmbedSize:       getenvInt("IMGSRCH_EMBED_IMGSZ", 224),
		PerImageObjs:    getenvInt("IMGSRCH_PER_IMAGE_OBJS", 2),
		QuerySingle:     getenvFloat("IMGSRCH_QUERY_SINGLE", 0.5),
		QueryMass:       getenvFloat("IMGSRCH_QUERY_MASS", 0.5),
		QueryFull:       getenvFloat("IMGSRCH_QUERY_FULL_WEIGHT", 0.3),
		HnswM:           getenvInt("IMGSRCH_HNSW_M", 32),
		HnswEfConstruct: getenvInt("IMGSRCH_HNSW_EF_CONSTRUCTION", 200),
		HnswEfSearch:    getenvInt("IMGSRCH_HNSW_EF_SEARCH", 96),
	}
}
