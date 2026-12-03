#!/usr/bin/env bash
# 一次建好 Pangolin (裝在 slam/deps/install, 不需 sudo) -> ORB_SLAM3 (套 orbslam3_egocap*.patch) -> egocap_slam。
# 需先安裝系統套件 (只有這步需要 sudo):
#   sudo apt install build-essential cmake git libeigen3-dev libopencv-dev libboost-serialization-dev libssl-dev \
#        libglew-dev libgl1-mesa-dev libegl1-mesa-dev libwayland-dev libxkbcommon-dev wayland-protocols libepoxy-dev
# 用法: bash slam/build_all.sh        (可重複執行,已完成的步驟會略過)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORB="$HERE/../ORB_SLAM3"
DEPS="$HERE/deps"
PREFIX="$DEPS/install"
JOBS="${JOBS:-$(nproc)}"

for cmd in cmake git g++; do
  command -v "$cmd" >/dev/null || { echo "缺少 $cmd,請先執行上面的 apt install"; exit 1; }
done
for hdr in /usr/include/eigen3/Eigen/Core /usr/include/opencv4/opencv2/core.hpp \
           /usr/include/boost/serialization/serialization.hpp /usr/include/openssl/md5.h /usr/include/GL/glew.h; do
  [ -e "$hdr" ] || { echo "缺少 $hdr,請先執行上面的 apt install"; exit 1; }
done

# 1. Pangolin v0.8
if [ ! -f "$PREFIX/lib/cmake/Pangolin/PangolinConfig.cmake" ]; then
  echo "== Pangolin v0.8"
  mkdir -p "$DEPS"
  [ -d "$DEPS/Pangolin" ] || git clone --depth 1 --branch v0.8 https://github.com/stevenlovegrove/Pangolin.git "$DEPS/Pangolin"
  cmake -S "$DEPS/Pangolin" -B "$DEPS/Pangolin/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_TESTS=OFF
  cmake --build "$DEPS/Pangolin/build" -j "$JOBS"
  cmake --install "$DEPS/Pangolin/build"
fi
export CMAKE_PREFIX_PATH="$PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"

# 2. ORB_SLAM3 (c++14 + SaveTrajectoryEgoCap + 逐幀重新最佳化用的介面)
if ! grep -q SaveTrajectoryEgoCap "$ORB/include/System.h"; then
  echo "== 套用 orbslam3_egocap.patch"
  patch -d "$ORB" -p1 < "$HERE/orbslam3_egocap.patch"
fi
# WaitForBackendEgoCap / GetFramePosesEgoCap (04_slam.py 第二輪: 每幀對最終地圖重新最佳化)
if ! grep -q GetFramePosesEgoCap "$ORB/include/System.h"; then
  echo "== 套用 orbslam3_egocap_refine.patch"
  patch -d "$ORB" -p1 < "$HERE/orbslam3_egocap_refine.patch"
fi
# ORBextractor::sMaskEgoCap (04_slam.py: 手 / 手臂遮罩內不取特徵點)
if ! grep -q sMaskEgoCap "$ORB/include/ORBextractor.h"; then
  echo "== 套用 orbslam3_egocap_mask.patch"
  patch -d "$ORB" -p1 < "$HERE/orbslam3_egocap_mask.patch"
fi
# Settings::fastInit + RGB-D-Inertial 不因「頭部移動太小」重置地圖 (04_slam.py 有 imu.csv 時)
if ! grep -q fastInit_ "$ORB/include/Settings.h"; then
  echo "== 套用 orbslam3_egocap_imu.patch"
  patch -d "$ORB" -p1 < "$HERE/orbslam3_egocap_imu.patch"
fi
# Thirdparty 沒指定 C++ 標準時 GCC 11 預設 C++17: Eigen 3.4 在 C++17 改用 aligned new/delete,
# 和 C++14 的 ORB_SLAM3 混用會在 g2o 釋放 edge 時 double free (BundleAdjustment 崩潰), 所以一律 C++14。
for d in DBoW2 g2o; do
  if [ ! -f "$ORB/Thirdparty/$d/lib/lib$d.so" ] || \
     ! grep -q "^CMAKE_CXX_STANDARD:UNINITIALIZED=14" "$ORB/Thirdparty/$d/build/CMakeCache.txt" 2>/dev/null; then
    echo "== Thirdparty/$d"
    cmake -S "$ORB/Thirdparty/$d" -B "$ORB/Thirdparty/$d/build" -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CXX_STANDARD=14 -DCMAKE_CXX_STANDARD_REQUIRED=ON -DCMAKE_CXX_EXTENSIONS=OFF
    cmake --build "$ORB/Thirdparty/$d/build" -j "$JOBS"
  fi
done
[ -f "$ORB/Vocabulary/ORBvoc.txt" ] || tar -xf "$ORB/Vocabulary/ORBvoc.txt.tar.gz" -C "$ORB/Vocabulary"
echo "== ORB_SLAM3"
cmake -S "$ORB" -B "$ORB/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ORB/build" -j "$JOBS" --target ORB_SLAM3

# 3. EgoCap 執行檔
echo "== egocap_slam"
cmake -S "$HERE" -B "$HERE/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$HERE/build" -j "$JOBS"
echo "完成: $HERE/build/egocap_slam"
