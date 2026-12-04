#include "LightGlue.h"
#include <iostream>

namespace ORB_SLAM3
{

LightGlue::LightGlue(const std::string &model_path, bool use_cuda, bool use_fp16)
    : mDevice(torch::kCPU), mbLoaded(false), mbFP16(use_fp16)
{
    if (use_cuda && torch::cuda::is_available())
        mDevice = torch::Device(torch::kCUDA);

#ifdef USE_TRT
    if (TRTConfig::Enabled() && mDevice.is_cuda() &&
        TRTConfig::EngineExists("lightglue_fp16.engine"))
    {
        mpTRTEngine = std::make_shared<TRTEngine>();
        if (mpTRTEngine->load(TRTConfig::EnginePath("lightglue_fp16.engine")))
        {
            mbUseTRT = true;
            mbLoaded = true;
            std::cout << "LightGlue: TensorRT backend (weights/lightglue_fp16.engine)"
                      << std::endl;
            return;
        }
        std::cout << "LightGlue: TRT engine load failed, falling back to libtorch" << std::endl;
    }
#endif

    try {
        mModel = torch::jit::load(model_path, mDevice);
        mModel.train(false);

        if (mbFP16 && mDevice.is_cuda())
            mModel.to(torch::kFloat16);

        mbLoaded = true;
        std::cout << "LightGlue model loaded from: " << model_path
                  << " (device: " << (mDevice.is_cuda() ? "CUDA" : "CPU")
                  << ", FP16: " << (mbFP16 && mDevice.is_cuda() ? "ON" : "OFF")
                  << ")" << std::endl;
    } catch (const c10::Error &e) {
        std::cerr << "Failed to load LightGlue model: " << e.what() << std::endl;
        mbLoaded = false;
    }
}

torch::Tensor LightGlue::normalizeKeypoints(const std::vector<cv::KeyPoint> &kpts,
                                              const cv::Size &image_size)
{
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor tensor = torch::zeros({(long)kpts.size(), 2}, opts);
    auto accessor = tensor.accessor<float, 2>();

    float w = (float)image_size.width;
    float h = (float)image_size.height;

    for (size_t i = 0; i < kpts.size(); i++) {
        // Normalize to [-1, 1]
        accessor[i][0] = 2.0f * kpts[i].pt.x / w - 1.0f;
        accessor[i][1] = 2.0f * kpts[i].pt.y / h - 1.0f;
    }

    return tensor;
}

torch::Tensor LightGlue::descriptorsToTensor(const cv::Mat &desc)
{
    auto tensor = torch::from_blob(
        (void*)desc.data,
        {desc.rows, desc.cols},
        torch::kFloat32
    ).clone();

    return tensor;
}

std::vector<LightGlueMatch> LightGlue::match(
    const std::vector<cv::KeyPoint> &kpts0,
    const cv::Mat &desc0,
    const std::vector<cv::KeyPoint> &kpts1,
    const cv::Mat &desc1,
    const cv::Size &image_size)
{
    std::vector<LightGlueMatch> matches;

    if (!mbLoaded || kpts0.empty() || kpts1.empty())
        return matches;

#ifdef USE_TRT
    if (mbUseTRT)
        return matchTRT(kpts0, desc0, kpts1, desc1, image_size);
#endif

    // Serialize all GPU inference calls across threads
    std::lock_guard<std::mutex> lock(getInferenceMutex());

    torch::NoGradGuard no_grad;

    // Prepare inputs
    auto kp0_tensor = normalizeKeypoints(kpts0, image_size).unsqueeze(0).to(mDevice);  // [1, N, 2]
    auto kp1_tensor = normalizeKeypoints(kpts1, image_size).unsqueeze(0).to(mDevice);  // [1, M, 2]
    auto desc0_tensor = descriptorsToTensor(desc0).unsqueeze(0).to(mDevice);            // [1, N, 256]
    auto desc1_tensor = descriptorsToTensor(desc1).unsqueeze(0).to(mDevice);            // [1, M, 256]

    if (mbFP16 && mDevice.is_cuda()) {
        kp0_tensor = kp0_tensor.to(torch::kFloat16);
        kp1_tensor = kp1_tensor.to(torch::kFloat16);
        desc0_tensor = desc0_tensor.to(torch::kFloat16);
        desc1_tensor = desc1_tensor.to(torch::kFloat16);
    }

    // Forward pass
    // Expected TorchScript interface: forward(kpts0, kpts1, desc0, desc1) -> (matches, scores)
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(kp0_tensor);
    inputs.push_back(kp1_tensor);
    inputs.push_back(desc0_tensor);
    inputs.push_back(desc1_tensor);

    try {
        auto output = mModel.forward(inputs);

        // Parse output: expect a tuple of (match_indices [K, 2], match_scores [K])
        auto output_tuple = output.toTuple();
        auto match_indices = output_tuple->elements()[0].toTensor().to(torch::kCPU).to(torch::kInt32);
        auto match_scores = output_tuple->elements()[1].toTensor().to(torch::kCPU).to(torch::kFloat32);

        int num_matches = match_indices.size(0);
        matches.reserve(num_matches);

        auto idx_acc = match_indices.accessor<int, 2>();
        auto score_acc = match_scores.accessor<float, 1>();

        for (int i = 0; i < num_matches; i++) {
            LightGlueMatch m;
            m.idx0 = idx_acc[i][0];
            m.idx1 = idx_acc[i][1];
            m.score = score_acc[i];
            matches.push_back(m);
        }
    } catch (const c10::Error &e) {
        std::cerr << "LightGlue inference failed: " << e.what() << std::endl;
    }

    // Ensure all GPU operations complete before releasing mutex
    if (mDevice.is_cuda())
        torch::cuda::synchronize();

    return matches;
}

#ifdef USE_TRT

std::vector<LightGlueMatch> LightGlue::matchTRT(
    const std::vector<cv::KeyPoint> &kpts0, const cv::Mat &desc0,
    const std::vector<cv::KeyPoint> &kpts1, const cv::Mat &desc1,
    const cv::Size &image_size)
{
    std::vector<LightGlueMatch> matches;

    // Serialize all GPU inference calls across threads (same discipline as
    // the libtorch path; TRTEngine itself is not thread-safe).
    std::lock_guard<std::mutex> lock(getInferenceMutex());
    torch::NoGradGuard no_grad;

    const long n0 = (long)kpts0.size();
    const long n1 = (long)kpts1.size();

    // Keypoints normalized to [-1,1] by image size (existing helper), then
    // re-normalized by the keypoint bounding box. The TorchScript model
    // applies this second step internally (cvg normalize_keypoints with
    // size=None is traced into the graph); the TRT engine does not, so it is
    // replicated here to keep both backends behavior-identical.
    auto bboxRenorm = [](torch::Tensor k) {
        auto mx = std::get<0>(k.max(0));
        auto mn = std::get<0>(k.min(0));
        auto size = mx - mn + 1.0;
        auto shift = size / 2.0;
        auto scale = std::get<0>(size.max(0)) / 2.0;
        return (k - shift) / scale;
    };
    auto bk0 = bboxRenorm(normalizeKeypoints(kpts0, image_size)).unsqueeze(0);
    auto bk1 = bboxRenorm(normalizeKeypoints(kpts1, image_size)).unsqueeze(0);
    auto d0 = descriptorsToTensor(desc0).unsqueeze(0);  // [1, n0, 256]
    auto d1 = descriptorsToTensor(desc1).unsqueeze(0);  // [1, n1, 256]

    std::unordered_map<std::string, torch::Tensor> inputs = {
        {"keypoints_0", bk0}, {"keypoints_1", bk1},
        {"descriptors_0", d0}, {"descriptors_1", d1}};
    if (!mpTRTEngine->setInputShape("keypoints_0", {1, n0, 2}) ||
        !mpTRTEngine->setInputShape("keypoints_1", {1, n1, 2}) ||
        !mpTRTEngine->setInputShape("descriptors_0", {1, n0, 256}) ||
        !mpTRTEngine->setInputShape("descriptors_1", {1, n1, 256}))
    {
        std::cerr << "LightGlue TRT: input shapes outside engine profile" << std::endl;
        return matches;
    }

    std::unordered_map<std::string, torch::Tensor> outputs;
    if (!mpTRTEngine->run(inputs, {"scores"}, outputs))
    {
        std::cerr << "LightGlue TRT inference failed" << std::endl;
        return matches;
    }
    auto scores = outputs["scores"].squeeze(0).to(torch::kCPU);  // [n0, n1]

    // Mutual-check + exp + threshold filter — identical semantics to the cvg
    // filter (threshold 0.1) baked into the TorchScript wrapper. The engine
    // has no dustbin rows, so no [:-1,:-1] slicing.
    auto max0 = scores.max(1);                    // over dim1 (n1) per row
    auto m0 = std::get<1>(max0);                  // [n0] best j per i
    auto v0 = std::get<0>(max0);                  // [n0]
    auto m1 = std::get<1>(scores.max(0));         // [n1] best i per j
    auto idxrow = torch::arange(n0, torch::TensorOptions().dtype(torch::kInt64));
    auto mutual = idxrow.eq(m1.gather(0, m0));    // [n0]
    auto ms0 = v0.exp().masked_fill(mutual.logical_not(), 0.0);
    auto valid = mutual & (ms0 > 0.1);

    auto m0_acc = m0.accessor<long, 1>();
    auto ms_acc = ms0.accessor<float, 1>();
    auto valid_acc = valid.accessor<bool, 1>();
    matches.reserve(valid.sum({0}).item<long>());
    for (long i = 0; i < n0; i++)
    {
        if (!valid_acc[i])
            continue;
        LightGlueMatch m;
        m.idx0 = (int)i;
        m.idx1 = (int)m0_acc[i];
        m.score = ms_acc[i];
        matches.push_back(m);
    }
    return matches;
}

#endif  // USE_TRT

}  // namespace ORB_SLAM3
