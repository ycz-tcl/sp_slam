/**
 * RealSense D435i RGBD live example for SP-SLAM3.
 *
 * Ported from duck_orbslam3 test/rgbd_D435i.cpp (ORB-SLAM3, catkin):
 *   - no ROS dependency: vocabulary / settings passed as command line arguments
 *   - inertial plumbing removed (the original enabled IMU streams but never
 *     fed them to TrackRGBD); color + depth only
 *   - SLAM_NO_VIEWER=1 disables the Pangolin viewer, like the other examples
 *
 * Usage:
 *   ./rgbd_D435i            (defaults resolved from the executable location)
 *   ./rgbd_D435i path_to_vocabulary path_to_settings   (optional overrides)
 *
 * The intrinsics of every D435i differ from factory calibration. The program
 * prints the actual camera intrinsics at startup — update the YAML if they do
 * not match.
 *
 * This file is part of a modified ORB-SLAM3, GPLv3 (see LICENSE.txt).
 */

#include <signal.h>
#include <unistd.h>
#include <limits.h>
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>

#include <opencv2/core/core.hpp>

#include <librealsense2/rs.hpp>

#include <System.h>
#include "global_defination/global_defination.h"

using namespace std;

static bool b_continue_session = true;

void exit_loop_handler(int s)
{
    cout << "Finishing session" << endl;
    b_continue_session = false;
}

// Given a vector of streams, find a stream to align depth with (prefer color).
rs2_stream find_stream_to_align(const std::vector<rs2::stream_profile> &streams)
{
    rs2_stream align_to = RS2_STREAM_ANY;
    bool depth_stream_found = false;
    bool color_stream_found = false;
    for (rs2::stream_profile sp : streams)
    {
        rs2_stream profile_stream = sp.stream_type();
        if (profile_stream != RS2_STREAM_DEPTH)
        {
            if (!color_stream_found)  // Prefer color
                align_to = profile_stream;

            if (profile_stream == RS2_STREAM_COLOR)
                color_stream_found = true;
        }
        else
        {
            depth_stream_found = true;
        }
    }

    if (!depth_stream_found)
        throw std::runtime_error("No Depth stream available");

    if (align_to == RS2_STREAM_ANY)
        throw std::runtime_error("No stream found to align with Depth");

    return align_to;
}

bool profile_changed(const std::vector<rs2::stream_profile> &current,
                     const std::vector<rs2::stream_profile> &prev)
{
    for (auto &&sp : prev)
    {
        auto itr = std::find_if(std::begin(current), std::end(current),
                                [&sp](const rs2::stream_profile &current_sp)
                                { return sp.unique_id() == current_sp.unique_id(); });
        if (itr == std::end(current))
            return true;
    }
    return false;
}

int main(int argc, char **argv)
{
    string vocab_file = (argc >= 3) ? argv[1] : WORK_SPACE_PATH + "/Vocabulary/superpoint_voc.bin";
    string settings_file = (argc >= 3) ? argv[2] : WORK_SPACE_PATH + "/Examples/RGBD-D435i/RealSense_D435i.yaml";

    cout << "Vocabulary: " << vocab_file << endl;
    cout << "Settings:   " << settings_file << endl;

    struct sigaction sigIntHandler;
    sigIntHandler.sa_handler = exit_loop_handler;
    sigemptyset(&sigIntHandler.sa_mask);
    sigIntHandler.sa_flags = 0;
    sigaction(SIGINT, &sigIntHandler, NULL);

    // ── Device enumeration & sensor options ────────────────────────────────
    rs2::context ctx;
    rs2::device_list devices = ctx.query_devices();
    rs2::device selected_device;
    if (devices.size() == 0)
    {
        std::cerr << "No device connected, please connect a RealSense device" << std::endl;
        return 1;
    }
    selected_device = devices[0];

    std::vector<rs2::sensor> sensors = selected_device.query_sensors();
    int index = 0;
    for (rs2::sensor sensor : sensors)
    {
        if (!sensor.supports(RS2_CAMERA_INFO_NAME))
            continue;
        ++index;
        if (index == 1)
        {
            // Stereo module (depth): emitter on, bounded auto-exposure
            sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 1);
            sensor.set_option(RS2_OPTION_AUTO_EXPOSURE_LIMIT, 50000);
            sensor.set_option(RS2_OPTION_EMITTER_ENABLED, 1);
        }
        if (index == 2)
        {
            // RGB camera: auto-exposure. (The duck_orbslam3 original pinned
            // exposure to 80 µs — fine outdoors, but nearly black indoors,
            // which yields 0 SuperPoint keypoints and silent no-init.)
            sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 1);
        }
    }

    // ── Pipeline configuration (color + depth, no IMU) ─────────────────────
    rs2::pipeline pipe;
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_RGB8, 30);
    cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);

    // start and stop just to get the necessary profile
    rs2::pipeline_profile pipe_profile = pipe.start(cfg);
    pipe.stop();

    rs2_stream align_to = find_stream_to_align(pipe_profile.get_streams());
    rs2::align align(align_to);
    pipe_profile = pipe.start(cfg);

    rs2::stream_profile cam_stream = pipe_profile.get_stream(RS2_STREAM_COLOR);
    rs2_intrinsics intrinsics_cam = cam_stream.as<rs2::video_stream_profile>().get_intrinsics();
    int width_img = intrinsics_cam.width;
    int height_img = intrinsics_cam.height;

    cout << "Color camera intrinsics (update the YAML if they differ):" << endl;
    cout << "  fx = " << intrinsics_cam.fx << endl;
    cout << "  fy = " << intrinsics_cam.fy << endl;
    cout << "  cx = " << intrinsics_cam.ppx << endl;
    cout << "  cy = " << intrinsics_cam.ppy << endl;
    cout << "  height = " << intrinsics_cam.height << endl;
    cout << "  width = " << intrinsics_cam.width << endl;
    cout << "  Coeff = " << intrinsics_cam.coeffs[0] << ", " << intrinsics_cam.coeffs[1] << ", "
         << intrinsics_cam.coeffs[2] << ", " << intrinsics_cam.coeffs[3] << ", "
         << intrinsics_cam.coeffs[4] << endl;
    cout << "  Model = " << intrinsics_cam.model << endl;

    // ── SLAM system ────────────────────────────────────────────────────────
    bool bUseViewer = (getenv("SLAM_NO_VIEWER") == nullptr);
    ORB_SLAM3::System SLAM(vocab_file, settings_file, ORB_SLAM3::System::RGBD, bUseViewer);

    double ttrack_mean = 0.;
    int n_frames = 0;

    // ── Per-second status line (mirrors the duck_orbslam3 throttled ROS log) ──
    const double kFramePeriod = 1.0 / 30.0;
    auto stat_window_start = chrono::steady_clock::now();
    long stat_slam_frames = 0, stat_cap_frames = 0;
    double stat_busy_sum = 0., stat_decode_sum = 0., stat_delay_sum = 0.;
    long drop_est_total = 0;
    double last_frame_ts = -1.0;

    while (b_continue_session)
    {
        rs2::frameset fs = pipe.wait_for_frames(5000 /* ms */);
        auto t_decode0 = chrono::steady_clock::now();

        if (profile_changed(pipe.get_active_profile().get_streams(), pipe_profile.get_streams()))
        {
            pipe_profile = pipe.get_active_profile();
            align_to = find_stream_to_align(pipe_profile.get_streams());
            align = rs2::align(align_to);
        }

        // Align depth to color
        rs2::frameset processed = align.process(fs);
        rs2::video_frame color_frame = processed.first(align_to);
        rs2::depth_frame depth_frame = processed.get_depth_frame();

        if (!color_frame || !depth_frame)
            continue;

        cv::Mat im(cv::Size(width_img, height_img), CV_8UC3,
                   (void *)color_frame.get_data(), cv::Mat::AUTO_STEP);
        cv::Mat depth(cv::Size(width_img, height_img), CV_16U,
                      (void *)depth_frame.get_data(), cv::Mat::AUTO_STEP);

        double timestamp = color_frame.get_timestamp() * 1e-3;

        // ── status accounting ─────────────────────────────────────────────
        stat_cap_frames++;
        if (last_frame_ts > 0.0)
        {
            double gap = timestamp - last_frame_ts;
            if (gap > 1.5 * kFramePeriod)
                drop_est_total += lround(gap / kFramePeriod) - 1;
        }
        last_frame_ts = timestamp;
        double now_sys = chrono::duration<double>(chrono::system_clock::now().time_since_epoch()).count();

        auto t1 = chrono::steady_clock::now();
        // decode = align + Mat wrap (from frameset arrival to SLAM-ready mats)
        double decode_dis = chrono::duration<double>(t1 - t_decode0).count();
        SLAM.TrackRGBD(im, depth, timestamp);
        auto t2 = chrono::steady_clock::now();

        double ttrack = chrono::duration_cast<chrono::duration<double>>(t2 - t1).count();
        ttrack_mean += ttrack;
        n_frames++;

        stat_slam_frames++;
        stat_busy_sum += decode_dis + ttrack;
        stat_decode_sum += decode_dis;
        stat_delay_sum += now_sys - timestamp;

        auto t_now = chrono::steady_clock::now();
        double win = chrono::duration<double>(t_now - stat_window_start).count();
        if (win >= 1.0)
        {
            double real_fps = stat_slam_frames / win;
            double cap_fps = stat_cap_frames / win;
            double busy = stat_slam_frames ? stat_busy_sum / stat_slam_frames : 0.0;
            double decode = stat_slam_frames ? stat_decode_sum / stat_slam_frames : 0.0;
            double delay = stat_slam_frames ? stat_delay_sum / stat_slam_frames : 0.0;
            const char *state = "?";
            switch (SLAM.GetTrackingState())
            {
            case -1: state = "NOT_READY"; break;
            case 0:  state = "NO_IMAGES"; break;
            case 1:  state = "INIT"; break;
            case 2:  state = "OK"; break;
            case 3:  state = "RECENTLY_LOST"; break;
            case 4:  state = "LOST"; break;
            }
            cout << "\033[1;36mRealFPS: " << fixed << setprecision(1) << setw(4) << real_fps
                 << " | CapFPS: " << setw(4) << cap_fps
                 << " | busy: " << setw(5) << busy * 1000.0 << "ms"
                 << " | decode: " << setw(5) << decode * 1000.0 << "ms"
                 << " | track: " << setw(5) << (busy - decode) * 1000.0 << "ms"
                 << " | delay: " << setw(3) << static_cast<int>(delay * 1000.0) << "ms"
                 << " | drop: " << drop_est_total
                 << " | state: " << state << "\033[0m" << endl;
            stat_window_start = t_now;
            stat_slam_frames = stat_cap_frames = 0;
            stat_busy_sum = stat_decode_sum = stat_delay_sum = 0.;
        }
    }

    cout << "-------" << endl;
    if (n_frames > 0)
        cout << "mean tracking time: " << ttrack_mean / n_frames << " s (" << n_frames
             << " frames)" << endl;
    cout << "-------" << endl;

    SLAM.Shutdown();
    SLAM.SaveTrajectoryTUM("CameraTrajectory.txt");
    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");

    pipe.stop();

    cout << "System shutdown!" << endl;
    return 0;
}
