#include "TRTBackend.h"

#include <atomic>
#include <cstdlib>
#include <fstream>
#include <iostream>

#ifdef USE_TRT
#include <c10/cuda/CUDAStream.h>
#endif

namespace ORB_SLAM3
{

// ---------------- TRTConfig ----------------

static std::atomic<bool> gTRTEnabled{std::getenv("SP_USE_TRT") != nullptr &&
                                      std::string(std::getenv("SP_USE_TRT")) == "1"};

bool TRTConfig::Enabled() { return gTRTEnabled.load(); }

void TRTConfig::SetEnabled(bool on) { gTRTEnabled.store(on); }

std::string TRTConfig::WeightsDir() { return WORK_SPACE_PATH + "/weights"; }

std::string TRTConfig::EnginePath(const std::string &filename)
{
    return WeightsDir() + "/" + filename;
}

bool TRTConfig::EngineExists(const std::string &filename)
{
    std::ifstream f(EnginePath(filename));
    return f.good();
}

#ifdef USE_TRT

// ---------------- TRTEngine ----------------

namespace
{

// TensorRT emits a lot of INFO noise; keep warnings and errors only.
class TRTLogger : public nvinfer1::ILogger
{
    void log(Severity severity, const char *msg) noexcept override
    {
        if (severity <= nvinfer1::ILogger::Severity::kWARNING)
            std::cerr << "[TRT] " << msg << std::endl;
    }
};

TRTLogger &getLogger()
{
    static TRTLogger logger;
    return logger;
}

std::vector<int64_t> dimsToVec(const nvinfer1::Dims &d)
{
    std::vector<int64_t> v;
    for (int i = 0; i < d.nbDims; i++) v.push_back(d.d[i]);
    return v;
}

}  // namespace

TRTEngine::TRTEngine() : mEngine(nullptr), mContext(nullptr) {}

TRTEngine::~TRTEngine()
{
    // TensorRT 10 removed ::destroy(); objects are deleted directly.
    if (mContext) { delete mContext; mContext = nullptr; }
    if (mEngine) { delete mEngine; mEngine = nullptr; }
}

bool TRTEngine::load(const std::string &engine_path)
{
    std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
    if (!f.good())
    {
        std::cerr << "TRT engine not found: " << engine_path << std::endl;
        return false;
    }
    size_t size = f.tellg();
    f.seekg(0);
    std::vector<char> buf(size);
    f.read(buf.data(), size);

    nvinfer1::IRuntime *runtime = nvinfer1::createInferRuntime(getLogger());
    mEngine = runtime->deserializeCudaEngine(buf.data(), size);
    if (!mEngine)
    {
        std::cerr << "TRT engine deserialization failed: " << engine_path << std::endl;
        return false;
    }
    mContext = mEngine->createExecutionContext();
    if (!mContext)
    {
        std::cerr << "TRT execution context creation failed: " << engine_path << std::endl;
        return false;
    }
    std::cout << "TensorRT engine loaded: " << engine_path << std::endl;
    return true;
}

bool TRTEngine::setInputShape(const std::string &name, const std::vector<int64_t> &shape)
{
    nvinfer1::Dims d;
    d.nbDims = static_cast<int32_t>(shape.size());
    for (size_t i = 0; i < shape.size(); i++) d.d[i] = shape[i];
    return mContext->setInputShape(name.c_str(), d);
}

torch::Tensor TRTEngine::allocateOutput(const std::string &name)
{
    nvinfer1::Dims d = mContext->getTensorShape(name.c_str());
    auto shape = dimsToVec(d);
    return torch::empty(shape, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
}

bool TRTEngine::run(const std::unordered_map<std::string, torch::Tensor> &inputs,
                    const std::vector<std::string> &output_names,
                    std::unordered_map<std::string, torch::Tensor> &outputs)
{
    outputs.clear();
    // Holders keep every (possibly re-created) CUDA tensor alive for the
    // whole enqueue: a tensor dying after setTensorAddress would let the
    // caching allocator reuse its memory (e.g. for the outputs allocated
    // below) while TRT still reads that address — use-after-free garbage.
    std::vector<torch::Tensor> keep_alive;
    keep_alive.reserve(inputs.size() + output_names.size());

    for (const auto &kv : inputs)
    {
        torch::Tensor t = kv.second;
        if (t.device().type() != torch::kCUDA)
            t = t.to(torch::kCUDA);
        t = t.to(torch::kFloat32).contiguous();
        keep_alive.push_back(t);
        if (!mContext->setTensorAddress(kv.first.c_str(), t.data_ptr()))
            return false;
    }
    for (const auto &name : output_names)
    {
        torch::Tensor t = allocateOutput(name);
        keep_alive.push_back(t);
        if (!mContext->setTensorAddress(name.c_str(), t.data_ptr()))
            return false;
        outputs[name] = t;
    }
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (!mContext->enqueueV3(stream))
        return false;
    cudaStreamSynchronize(stream);
    return true;
}

// ---------------- TRTSuperPoint ----------------

TRTSuperPoint::TRTSuperPoint() : SuperPoint() {}

bool TRTSuperPoint::loadEngine(const std::string &engine_path)
{
    return mEngine.load(engine_path);
}

std::vector<torch::Tensor> TRTSuperPoint::forward(torch::Tensor x)
{
    // Contract identical to SuperPoint::forward:
    //   in : [B,1,H,W] float in [0,1]
    //   out: {prob [B,H,W], desc [B,256,H/8,W/8] (channel-L2 normalized)}
    // On failure returns {} — SPdetect checks and yields no keypoints.
    std::vector<torch::Tensor> ret;
    if (!mEngine.isLoaded() || x.size(0) != 1)
        return ret;

    std::unordered_map<std::string, torch::Tensor> inputs;
    inputs["input"] = x;
    std::unordered_map<std::string, torch::Tensor> outputs;
    if (!mEngine.setInputShape("input", {x.size(0), x.size(1), x.size(2), x.size(3)}))
        return ret;
    if (!mEngine.run(inputs, {"prob", "descriptors"}, outputs))
        return ret;

    ret.push_back(outputs["prob"]);         // [1,H,W]
    ret.push_back(outputs["descriptors"]);   // [1,256,H/8,W/8] on CUDA
    return ret;
}

#endif  // USE_TRT

}  // namespace ORB_SLAM3
