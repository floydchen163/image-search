// Package vision 图像预处理（按 PIL / OpenCV 的定点实现对齐）：
//   - LoadRGB/LoadBGR：解码并以指定通道顺序返回 NRGBA
//   - ResizePIL：复刻 PIL Image.resize(..., BILINEAR)
//   - ResizeOpenCV：复刻 cv2.resize(..., INTER_LINEAR)（ultralytics letterbox 用）
//   - Letterbox：ultralytics 式缩放+填充（pad=114）
//   - EmbedInput：DINOv3 预处理（224×224，RGB，ImageNet 均值方差）
package vision

import (
	"image"
	"image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// LoadRGB 解码为 RGB 顺序的 NRGBA。
func LoadRGB(path string) (*image.NRGBA, error) {
	img, err := decode(path)
	if err != nil {
		return nil, err
	}
	return toNRGBA(img), nil
}

// LoadBGR 解码并交换 R/B（等价 OpenCV imread 的通道顺序，供 ultralytics 输入）。
func LoadBGR(path string) (*image.NRGBA, error) {
	n, err := LoadRGB(path)
	if err != nil {
		return nil, err
	}
	for i := 0; i < len(n.Pix); i += 4 {
		n.Pix[i], n.Pix[i+2] = n.Pix[i+2], n.Pix[i]
	}
	return n, nil
}

func decode(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	switch strings.ToLower(filepath.Ext(path)) {
	case ".png":
		return png.Decode(f)
	default:
		return jpeg.Decode(f)
	}
}

func toNRGBA(img image.Image) *image.NRGBA {
	if n, ok := img.(*image.NRGBA); ok {
		return n
	}
	b := img.Bounds()
	dst := image.NewNRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			r, g, bl, a := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			i := dst.PixOffset(x, y)
			dst.Pix[i] = uint8(r >> 8)
			dst.Pix[i+1] = uint8(g >> 8)
			dst.Pix[i+2] = uint8(bl >> 8)
			dst.Pix[i+3] = uint8(a >> 8)
		}
	}
	return dst
}

// ResizePIL 等价 PIL Image.resize(BILINEAR)：源坐标 (d+0.5)*scale-0.5，2×2 双线性。
// 与 Pillow 的定点实现差在舍入，像素级误差很小。
func ResizePIL(src *image.NRGBA, dstW, dstH int) *image.NRGBA {
	if dstW <= 0 || dstH <= 0 {
		return image.NewNRGBA(image.Rect(0, 0, max(dstW, 1), max(dstH, 1)))
	}
	sb := src.Bounds()
	sw, sh := sb.Dx(), sb.Dy()
	if dstW == sw && dstH == sh {
		out := image.NewNRGBA(image.Rect(0, 0, dstW, dstH))
		copy(out.Pix, src.Pix)
		return out
	}
	dst := image.NewNRGBA(image.Rect(0, 0, dstW, dstH))
	sx := float64(sw) / float64(dstW)
	sy := float64(sh) / float64(dstH)
	for dy := 0; dy < dstH; dy++ {
		fy := clampF((float64(dy)+0.5)*sy-0.5, 0, float64(sh-1))
		y0 := int(math.Floor(fy))
		y1 := min(y0+1, sh-1)
		wy := fy - float64(y0)
		for dx := 0; dx < dstW; dx++ {
			fx := clampF((float64(dx)+0.5)*sx-0.5, 0, float64(sw-1))
			x0 := int(math.Floor(fx))
			x1 := min(x0+1, sw-1)
			wx := fx - float64(x0)
			i00 := src.PixOffset(x0, y0)
			i10 := src.PixOffset(x1, y0)
			i01 := src.PixOffset(x0, y1)
			i11 := src.PixOffset(x1, y1)
			o := dst.PixOffset(dx, dy)
			for ch := 0; ch < 3; ch++ {
				v := float64(src.Pix[i00+ch])*(1-wx)*(1-wy) +
					float64(src.Pix[i10+ch])*wx*(1-wy) +
					float64(src.Pix[i01+ch])*(1-wx)*wy +
					float64(src.Pix[i11+ch])*wx*wy
				dst.Pix[o+ch] = uint8(math.Round(v))
			}
			dst.Pix[o+3] = 255
		}
	}
	return dst
}

type pilCoeff struct {
	xmin int
	coef []float32
}

// ResizeOpenCV 等价 cv2.resize(INTER_LINEAR)：源坐标 (d+0.5)*scale-0.5 的 2×2 双线性。
// 与 OpenCV 的 u8 定点实现差在舍入（<1 灰度级）；剩余差异主要来自 JPEG 解码器。
func ResizeOpenCV(src *image.NRGBA, dstW, dstH int) *image.NRGBA {
	sb := src.Bounds()
	sw, sh := sb.Dx(), sb.Dy()
	dst := image.NewNRGBA(image.Rect(0, 0, dstW, dstH))
	if dstW == sw && dstH == sh {
		copy(dst.Pix, src.Pix)
		return dst
	}
	sx := float64(sw) / float64(dstW)
	sy := float64(sh) / float64(dstH)
	for dy := 0; dy < dstH; dy++ {
		fy := clampF((float64(dy)+0.5)*sy-0.5, 0, float64(sh-1))
		y0 := int(fy)
		y1 := min(y0+1, sh-1)
		wy := fy - float64(y0)
		for dx := 0; dx < dstW; dx++ {
			fx := clampF((float64(dx)+0.5)*sx-0.5, 0, float64(sw-1))
			x0 := int(fx)
			x1 := min(x0+1, sw-1)
			wx := fx - float64(x0)
			i00 := src.PixOffset(x0, y0)
			i10 := src.PixOffset(x1, y0)
			i01 := src.PixOffset(x0, y1)
			i11 := src.PixOffset(x1, y1)
			o := dst.PixOffset(dx, dy)
			for ch := 0; ch < 3; ch++ {
				v := float64(src.Pix[i00+ch])*(1-wx)*(1-wy) +
					float64(src.Pix[i10+ch])*wx*(1-wy) +
					float64(src.Pix[i01+ch])*(1-wx)*wy +
					float64(src.Pix[i11+ch])*wx*wy
				dst.Pix[o+ch] = uint8(math.Round(v))
			}
			dst.Pix[o+3] = 255
		}
	}
	return dst
}

// DetectInput 检测预处理结果（CHW，0..1）。
type DetectInput struct {
	CHW   []float32
	Scale float64
	PadX  float64
	PadY  float64
	W, H  int
}

// Letterbox 等价 ultralytics LetterBox((size,size), auto=False) + 归一化。
func Letterbox(img *image.NRGBA, size int) DetectInput {
	b := img.Bounds()
	W, H := b.Dx(), b.Dy()
	scale := math.Min(float64(size)/float64(W), float64(size)/float64(H))
	nw := int(math.Round(float64(W) * scale))
	nh := int(math.Round(float64(H) * scale))
	resized := ResizeOpenCV(img, nw, nh)
	padX := float64(size-nw) / 2
	padY := float64(size-nh) / 2
	offX := int(padX)
	offY := int(padY)

	chw := make([]float32, 3*size*size)
	for i := range chw {
		chw[i] = 114.0 / 255.0
	}
	for y := 0; y < nh; y++ {
		for x := 0; x < nw; x++ {
			i := resized.PixOffset(x, y)
			yy, xx := y+offY, x+offX
			if yy < 0 || yy >= size || xx < 0 || xx >= size {
				continue
			}
			idx := yy*size + xx
			chw[idx] = float32(resized.Pix[i]) / 255.0
			chw[size*size+idx] = float32(resized.Pix[i+1]) / 255.0
			chw[2*size*size+idx] = float32(resized.Pix[i+2]) / 255.0
		}
	}
	return DetectInput{CHW: chw, Scale: scale, PadX: padX, PadY: padY, W: W, H: H}
}

var (
	dinoMean = [3]float32{0.485, 0.456, 0.406}
	dinoStd  = [3]float32{0.229, 0.224, 0.225}
)

// EmbedInput DINOv3 预处理：PIL 双线性 224×224（RGB），ImageNet 归一化，输出 CHW。
func EmbedInput(img *image.NRGBA, size int) []float32 {
	resized := ResizePIL(img, size, size)
	out := make([]float32, 3*size*size)
	for y := 0; y < size; y++ {
		for x := 0; x < size; x++ {
			i := resized.PixOffset(x, y)
			idx := y*size + x
			out[idx] = (float32(resized.Pix[i])/255.0 - dinoMean[0]) / dinoStd[0]
			out[size*size+idx] = (float32(resized.Pix[i+1])/255.0 - dinoMean[1]) / dinoStd[1]
			out[2*size*size+idx] = (float32(resized.Pix[i+2])/255.0 - dinoMean[2]) / dinoStd[2]
		}
	}
	return out
}

// Crop 截取 [x1,y1,x2,y2)。
func Crop(img *image.NRGBA, x1, y1, x2, y2 int) *image.NRGBA {
	sb := img.Bounds()
	x1, y1 = clampInt(x1, 0, sb.Dx()), clampInt(y1, 0, sb.Dy())
	x2, y2 = clampInt(x2, 0, sb.Dx()), clampInt(y2, 0, sb.Dy())
	if x2 <= x1 || y2 <= y1 {
		return image.NewNRGBA(image.Rect(0, 0, 1, 1))
	}
	sub := image.NewNRGBA(image.Rect(0, 0, x2-x1, y2-y1))
	for y := 0; y < y2-y1; y++ {
		copy(sub.Pix[y*sub.Stride:(y+1)*sub.Stride],
			img.Pix[(y1+y)*img.Stride+x1*4:(y1+y)*img.Stride+x2*4])
	}
	return sub
}

// SaveJPEG 保存为 JPEG。
func SaveJPEG(img image.Image, path string, quality int) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return jpeg.Encode(f, img, &jpeg.Options{Quality: quality})
}

// Thumbnail 等比缩放到最长边不超过 n。
func Thumbnail(img *image.NRGBA, n int) *image.NRGBA {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= n && h <= n {
		return img
	}
	if w >= h {
		return ResizePIL(img, n, int(math.Round(float64(h)*float64(n)/float64(w))))
	}
	return ResizePIL(img, int(math.Round(float64(w)*float64(n)/float64(h))), n)
}

func clampF(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// ToNRGBA 把任意解码结果转成 NRGBA（供上传图使用，等价 LoadRGB 的转换步骤）。
func ToNRGBA(img image.Image) *image.NRGBA { return toNRGBA(img) }
