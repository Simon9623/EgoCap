cmake_minimum_required(VERSION 3.10)
project(egocap_slam)

# 由 slam/build_all.sh 建置; 需先編好 ../ORB_SLAM3 (含 orbslam3_egocap.patch)
set(ORB_SLAM3_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../ORB_SLAM3)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -Wall -O3 -march=native")

find_package(OpenCV 4.4 REQUIRED)
find_package(Eigen3 3.1.0 REQUIRED)
find_package(Pangolin REQUIRED)

include_directories(
  ${ORB_SLAM3_DIR}
  ${ORB_SLAM3_DIR}/include
  ${ORB_SLAM3_DIR}/include/CameraModels
  ${ORB_SLAM3_DIR}/Thirdparty/Sophus
  ${EIGEN3_INCLUDE_DIR}
  ${Pangolin_INCLUDE_DIRS}
)

add_executable(egocap_slam egocap_slam.cc)
target_link_libraries(egocap_slam
  ${ORB_SLAM3_DIR}/lib/libORB_SLAM3.so
  ${ORB_SLAM3_DIR}/Thirdparty/DBoW2/lib/libDBoW2.so
  ${ORB_SLAM3_DIR}/Thirdparty/g2o/lib/libg2o.so
  ${OpenCV_LIBS}
  ${Pangolin_LIBRARIES}
  -lboost_serialization
  -lcrypto
)
# Pangolin 裝在 slam/deps/install (非系統路徑): 用舊式 DT_RPATH, 間接相依 (libpango_display -> libpango_windowing) 也找得到
get_filename_component(PANGOLIN_LIB_DIR "${Pangolin_DIR}/../.." ABSOLUTE)
set_target_properties(egocap_slam PROPERTIES BUILD_RPATH "${PANGOLIN_LIB_DIR}")
target_link_options(egocap_slam PRIVATE -Wl,--disable-new-dtags)
