#ifndef LIGHTGLUE_H
#define LIGHTGLUE_H

#include <torch/torch.h>
#include <torch/script.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <mutex>

#ifdef EIGEN_MPL2_ONLY
#undef EIGEN_MPL2_ONLY
#endif

#include "TRTBackend.h"

namespace ORB_SLAM3
{

struct LightGlueMatch {
    int idx0;       // keypoint index in image 0
    int idx1;       // keypoint index in image 1
    float score;    // match confidence
};

class LightGlue {
public:
    LightGlue(const std::string &model_path, bool use_cuda = true, bool use_fp16 = false);

    // Match two sets of keypoints + descriptors
    // keypoints: [N,2] (x,y) pixel coordinates
    // descriptors: [N,256] float descriptors
    // image_size: (width, height) for coordinate normalization
    std::vector<LightGlueMatch> match(
        const std::vector<cv::KeyPoint> &kpts0,
        const cv::Mat &desc0,
        const std::vector<cv::KeyPoint> &kpts1,
        const cv::Mat &desc1,
        const cv::Size &image_size);

    bool isLoaded() const { return mbLoaded; }

    // Thread-safe GPU inference mutex (shared across all LightGlue instances)
    static std::mutex& getInferenceMutex() {
        static std::mutex mtx;
        return mtx;
    }

private:
    // Normalize keypoints to [-1, 1] range
    torch::Tensor normalizeKeypoints(const std::vector<cv::KeyPoint> &kpts,
                                     const cv::Size &image_size);

    // Convert cv::Mat descriptors to Tensor
    torch::Tensor descriptorsToTensor(const cv::Mat &desc);

    // TensorRT inference path: engine outputs a raw [1, N0, N1] log-prob
    // score matrix; the mutual-check + exp + threshold filter (identical to
    // the cvg filter_threshold=0.1 semantics baked into the TorchScript
    // wrapper) runs here.
    std::vector<LightGlueMatch> matchTRT(
        const std::vector<cv::KeyPoint> &kpts0, const cv::Mat &desc0,
        const std::vector<cv::KeyPoint> &kpts1, const cv::Mat &desc1,
        const cv::Size &image_size);

    torch::jit::script::Module mModel;
    torch::Device mDevice;
    bool mbLoaded;
    bool mbFP16;
    bool mbUseTRT = false;
#ifdef USE_TRT
    std::shared_ptr<TRTEngine> mpTRTEngine;
#endif
};

}  // namespace ORB_SLAM3

#endif // LIGHTGLUE_H
