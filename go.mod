module github.com/cxf/image-search-go

go 1.26.0

require (
	github.com/yalue/onnxruntime_go v1.38.0
	github.com/zvec-ai/zvec-go v0.8.0
)

require github.com/ebitengine/purego v0.10.1 // indirect

replace github.com/zvec-ai/zvec-go => ./third_party/zvec-go
