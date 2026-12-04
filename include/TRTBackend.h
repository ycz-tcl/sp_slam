#ifndef TRT_BACKEND_H
#define TRT_BACKEND_H

#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

#include <torch/torch.h>

#ifdef EIGEN_MPL2_ONLY
#undef EIGEN_MPL2_ONLY
#endif

#include "global_defination/global_defination.h"  // WORK_SPACE_PATH
#include "SuperPoint.h"

#ifdef USE_TRT
// CUDA/TRT headers MUST be included outside any namespace: they declare
// global functions (::cudaLaunchKernel etc.) that break otherwise.
#include <NvInfer.h>
#include <cuda_runtime.h>
#endif

namespace ORB_SLAM3
{

// Global TensorRT switch, set once by the System ctor from the yaml key
// `UseTensorRT` (1/0). Engines are looked up under WORK_SPACE_PATH/weights/.
// Also settable via env SP_USE_TRT=1 for examples that bypass System yaml.
namespace TRTConfig
{
bool Enabled();
void SetEnabled(bool on);
std::string WeightsDir();
std::string EnginePath(const std::string &filename);
bool EngineExists(const std::string &filename);
}

#ifdef USE_TRT

// Minimal TensorRT 10 engine wrapper. I/O buffers are torch CUDA tensors;
// every input tensor is made contiguous before its data_ptr is handed to TRT
// (TRT reads dense row-major memory and ignores strides — feeding a
// transposed view silently produces garbage).
//
// NOT internally thread-safe: callers serialize through
// LightGlue::getInferenceMutex(), same as the libtorch paths.
class TRTEngine
{
public:
    TRTEngine();
    ~TRTEngine();

    // Returns false if the file is missing or deserialization fails.
    bool load(const std::string &engine_path);

    bool isLoaded() const { return mContext != nullptr; }

    // Set input shape (required for dynamic-dim engines before first run).
    bool setInputShape(const std::string &name, const std::vector<int64_t> &shape);

    // Allocate an output tensor with the shape the context currently holds.
    torch::Tensor allocateOutput(const std::string &name);

    // Runs one inference. inputs: engine tensor name -> CUDA fp32 tensor
    // (contiguity enforced inside). Executes on the current torch CUDA
    // stream, then synchronizes the device.
    bool run(const std::unordered_map<std::string, torch::Tensor> &inputs,
             const std::vector<std::string> &output_names,
             std::unordered_map<std::string, torch::Tensor> &outputs);

private:
    nvinfer1::ICudaEngine *mEngine;
    nvinfer1::IExecutionContext *mContext;
};

// Drop-in replacement for the libtorch SuperPoint module: same forward
// contract as SuperPoint::forward (image [B,1,H,W] float in [0,1] ->
// {prob [B,H,W], desc [B,256,H/8,W/8]}), so SPdetect() and all of its
// post-processing (threshold / grid_sample / NMS) run unchanged.
// SuperPoint::forward is virtual when USE_TRT is on.
class TRTSuperPoint : public SuperPoint
{
public:
    TRTSuperPoint();
    bool loadEngine(const std::string &engine_path);
    std::vector<torch::Tensor> forward(torch::Tensor x) override;

private:
    TRTEngine mEngine;
};

#endif  // USE_TRT

}  // namespace ORB_SLAM3

#endif  // TRT_BACKEND_H
