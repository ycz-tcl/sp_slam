# RGBD RealSense D435i Live Example — Design

Date: 2026-12-01
Status: approved (user confirmed), implemented

## Goal

Port `duck_orbslam3/test/rgbd_D435i.cpp` (ORB-SLAM3, catkin workspace) into SP-SLAM3
as a live RGBD example: RealSense D435i color + aligned depth streamed to
`System::TrackRGBD`, with the SuperPoint/LightGlue/CosPlace pipeline enabled.

## Decisions

| Topic | Decision | Why |
|-------|----------|-----|
| CLI | `./rgbd_D435i` — no arguments required; `<vocab> <settings>` optional overrides | User request: default paths must work without arguments |
| Default path resolution | Runtime self-location via `/proc/self/exe` → repo root (user-confirmed over a compile-time `WORK_SPACE_PATH` macro) | The macro bakes the build machine's absolute path into the binary and breaks when the binary is copied to another machine/dir (e.g. Jetson deployment); self-location works anywhere as long as the repo layout is intact |
| System API | `while (b_continue_session)` only | SP-SLAM3's System has no `isShutDown()` (that was a duck_orbslam3 extension) |
| IMU | Removed entirely (streams, callback, interpolation) | The reference enables IMU streams but never feeds them to `TrackRGBD` — dead code; SP-SLAM3 has no IMU_RGBD sensor mode |
| Frame loop | Synchronous `wait_for_frames → align.process → TrackRGBD` | Without the callback plumbing there is no reason for the cond-var dance |
| Kept from reference | device options (emitter on, AE limit), `find_stream_to_align`, `profile_changed`, intrinsics printout | Robustness + every D435i has different factory calibration, so the printout prompts the user to fix the YAML |
| Viewer | `SLAM_NO_VIEWER=1` env support | Consistent with the other examples |
| Trajectory | `SaveTrajectoryTUM` | EuRoC-format savers are monocular-specific |
| Location | `Examples/RGBD-D435i/` | Follows ORB-SLAM3 `Examples/<Sensor>-<Source>` convention |
| Build guard | `if(TARGET realsense2::realsense2)` | `find_package(realsense2)` already existed but was unused; machines without librealsense2 must still build cleanly |

## Bug found & fixed during port

`include/Tracking.h`: `float mbf;` had no default and `Camera.bf` is only read in
STEREO modes (`src/Tracking.cc` ParseCamParamFile). In RGBD, `mbf` was
uninitialized garbage and `mThDepth = mbf*ThDepth/fx` produced a random
close/far threshold. Fix: `float mbf = 0;` (gives the historic ORB-SLAM RGBD
behavior: threshold 0 → all map points classified far).

## Files

- `Examples/RGBD-D435i/rgbd_D435i.cc` (new)
- `Examples/RGBD-D435i/RealSense_D435i.yaml` (new — intrinsics from the
  reference device; SP-SLAM3 key style: `Camera.fx`, `ThDepth`, `DepthMapFactor`
  without the `Stereo.`/`RGBD.` prefixes)
- `CMakeLists.txt` (add guarded target, output dir `Examples/RGBD-D435i/`)
- `include/Tracking.h` (mbf default-init fix)

## Verification

- Build: `bash build.sh --libtorch-path ...` compiles the new target.
- Runtime: no D435i currently attached to this machine — live run deferred until
  hardware is plugged in; on startup the example prints real intrinsics, user
  reconciles them with the YAML.
