cmake_minimum_required(VERSION 3.5)
project(ORB_SLAM3)

IF(NOT CMAKE_BUILD_TYPE)
  SET(CMAKE_BUILD_TYPE Release)
ENDIF()

MESSAGE("Build type: " ${CMAKE_BUILD_TYPE})

# Pin Eigen object alignment/sizeof for every TU in this build. Without this,
# layout depends on build type / -march=native (AVX → 32-byte Eigen alignment,
# sizeof(VertexSE3Expmap) 272→288), and libORB_SLAM3.so can disagree with the
# prebuilt Thirdparty/g2o/lib/libg2o.so on the same class → new/delete size
# mismatch → heap corruption at g2o vertex teardown ("double free or corruption").
# 16 bytes == operator new's native guarantee, so C++17 aligned delete never engages.
# Keep in sync with Thirdparty/g2o/CMakeLists.txt.
add_compile_definitions(EIGEN_MAX_ALIGN_BYTES=16)

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}  -Wall   -O3")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall   -O3")
set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -march=native")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -march=native")
if(NOT DEFINED Torch_DIR)
  if(DEFINED ENV{TORCH_DIR})
    set(Torch_DIR $ENV{TORCH_DIR})
  else()
    set(Torch_DIR "/usr/local/libtorch/share/cmake/Torch")
  endif()
endif()
find_package(Torch REQUIRED)

# ---- Optional TensorRT backend (USE_TRT) ---------------------------------
# Engines are built per-device from ONNX (scripts/export_*_onnx.py + trtexec);
# the runtime switch is the yaml key UseTensorRT + weights/*.engine files.
file(GLOB TRT_LIB_DIRS /usr/local/TensorRT-*/lib)
file(GLOB TRT_INC_DIRS /usr/local/TensorRT-*/include)
find_library(NVINFER_LIB nvinfer HINTS ${TRT_LIB_DIRS} /usr/lib/x86_64-linux-gnu)
find_path(NVINFER_INCLUDE_DIR NvInfer.h HINTS ${TRT_INC_DIRS})
find_library(CUDART_LIB cudart HINTS /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu)
if(NVINFER_LIB AND NVINFER_INCLUDE_DIR AND CUDART_LIB)
    set(USE_TRT ON)
    message(STATUS "TensorRT found: ${NVINFER_LIB}")
    message(STATUS "TensorRT include: ${NVINFER_INCLUDE_DIR}")
else()
    set(USE_TRT OFF)
    message(STATUS "TensorRT not found — building with libtorch inference only")
endif()

include(CheckCXXCompilerFlag)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

LIST(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake_modules)
find_package(Sophus REQUIRED)

find_package(OpenCV 4 QUIET)
if(NOT OpenCV_FOUND)
   find_package(OpenCV 3 QUIET)
   if(NOT OpenCV_FOUND)
      message(FATAL_ERROR "OpenCV >= 3.0 not found.")
   endif()
endif()

MESSAGE("OPENCV VERSION:")
MESSAGE(${OpenCV_VERSION})

find_package(Eigen3 3.1.0 REQUIRED)
find_package(Pangolin REQUIRED)
find_package(realsense2)

include_directories(
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/include/CameraModels
        ${EIGEN3_INCLUDE_DIR}
        ${Pangolin_INCLUDE_DIRS}
        ${PROJECT_SOURCE_DIR}/Thirdparty/Sophus
)

add_compile_options(
    -Wno-unused-but-set-variable
    -Wno-deprecated-declarations
    -Wno-reorder
    -Wno-sign-compare
    -Wno-unused-variable
    -Wno-maybe-uninitialized
)

# SuperPoint modunu aktif etmek için ORBFEATURES makrosunu 0 yapıyoruz
add_definitions(-DUSE_ORBFEATURES=0)

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)

add_library(${PROJECT_NAME} SHARED
        src/System.cc
        src/Tracking.cc
        src/LocalMapping.cc
        src/LoopClosing.cc

        src/SPextractor.cc
        src/SPmatcher.cc
	    src/SuperPoint.cc
        src/LightGlue.cc
        src/PlaceRecognition.cc
        src/TRTBackend.cc

        src/FrameDrawer.cc
        src/Converter.cc
        src/MapPoint.cc
        src/KeyFrame.cc
        src/Atlas.cc
        src/Map.cc
        src/MapDrawer.cc
        src/Optimizer.cc
        src/PnPsolver.cc
        src/Frame.cc
        src/KeyFrameDatabase.cc
        src/Sim3Solver.cc
        src/Initializer.cc
        src/Viewer.cc
        src/ImuTypes.cc
        src/G2oTypes.cc
        src/CameraModels/Pinhole.cpp
        src/CameraModels/KannalaBrandt8.cpp
        src/OptimizableTypes.cpp
        src/MLPnPsolver.cpp
        src/Timestamp.cpp
        src/Random.cpp

        include/Random.h
        include/Timestamp.h
        include/System.h
        include/Tracking.h
        include/LocalMapping.h
        include/LoopClosing.h

        include/SPextractor.h
        include/SPmatcher.h
	    include/SPVocabulary.h
	    include/SuperPoint.h
        include/LightGlue.h
        include/PlaceRecognition.h

        include/FrameDrawer.h
        include/Converter.h
        include/MapPoint.h
        include/KeyFrame.h
        include/Atlas.h
        include/Map.h
        include/MapDrawer.h
        include/Optimizer.h
        include/PnPsolver.h
        include/Frame.h
        include/KeyFrameDatabase.h
        include/Sim3Solver.h
        include/Initializer.h
        include/Viewer.h
        include/ImuTypes.h
        include/G2oTypes.h
        include/CameraModels/GeometricCamera.h
        include/CameraModels/Pinhole.h
        include/CameraModels/KannalaBrandt8.h
        include/OptimizableTypes.h
        include/MLPnPsolver.h
        include/TwoViewReconstruction.h
        src/TwoViewReconstruction.cc)

add_subdirectory(Thirdparty/g2o)

target_link_libraries(${PROJECT_NAME}
	${TORCH_LIBRARIES}
        ${OpenCV_LIBS}
        ${EIGEN3_LIBS}
        ${Pangolin_LIBRARIES}
        ${PROJECT_SOURCE_DIR}/Thirdparty/DBoW3/lib/libDBoW3.so
        ${PROJECT_SOURCE_DIR}/Thirdparty/g2o/lib/libg2o.so
        -lboost_serialization
        -lcrypto
        )

if(USE_TRT)
    target_compile_definitions(${PROJECT_NAME} PRIVATE USE_TRT)
    target_include_directories(${PROJECT_NAME} PRIVATE ${NVINFER_INCLUDE_DIR})
    target_link_libraries(${PROJECT_NAME} ${NVINFER_LIB} ${CUDART_LIB})
    # Jetson apt libnvinfer.so carries undefined nvdla::* refs (DLA compiler
    # API, lazily bound, never called on our paths). Desktop tarballs don't
    # have them, but executables linking transitively fail with
    # --no-allow-shlib-undefined (the default for final links) on Jetson.
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--allow-shlib-undefined")
endif()

# Build examples

#Monocular examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Monocular)

# Force system OpenCV library path to avoid /usr/local/lib ABI conflict
link_directories(BEFORE /usr/lib/x86_64-linux-gnu)

add_executable(mono_webcam
        Examples/Monocular/mono_webcam.cc)
target_link_libraries(mono_webcam ${PROJECT_NAME} ${OpenCV_LIBS})

add_executable(mono_live
        Examples/Monocular/mono_live.cc)
target_link_libraries(mono_live ${PROJECT_NAME} ${OpenCV_LIBS})

add_executable(mono_euroc
        Examples/Monocular/mono_euroc.cc)
target_link_libraries(mono_euroc ${PROJECT_NAME} ${OpenCV_LIBS})

add_executable(mono_teknofest
        Examples/Monocular/mono_teknofest.cc)
target_link_libraries(mono_teknofest ${PROJECT_NAME} ${OpenCV_LIBS})

# RealSense D435i RGBD live example — only built when the SDK is present
if(TARGET realsense2::realsense2)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/RGBD-D435i)
    add_executable(rgbd_D435i
            Examples/RGBD-D435i/rgbd_D435i.cc)
    target_link_libraries(rgbd_D435i ${PROJECT_NAME} ${OpenCV_LIBS} realsense2::realsense2)
else()
    message(STATUS "realsense2 SDK not found — skipping rgbd_D435i example")
endif()

# Tools
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/tools)

add_executable(convert_vocab tools/convert_vocab.cc)
target_link_libraries(convert_vocab
        ${OpenCV_LIBS}
        ${PROJECT_SOURCE_DIR}/Thirdparty/DBoW3/lib/libDBoW3.so)
