// EgoCap: 離線對一個 RealSense D435f session 跑 ORB-SLAM3 RGB-D-Inertial / RGB-D (由 04_slam.py 呼叫)。
//
// 用法: egocap_slam settings.yaml ORBvoc.txt video.mp4 frames.csv imu.csv out_dir --rgbd W H [--no-viewer] [--rate R]
//       [--no-imu] [--mask] [--refine [--no-joint-ba] [--ba-iters N] [--ba-stride S]]
//   --rgbd W H: 由 stdin 讀深度, 每一列 frames.csv 依序一張 W*H uint16 (little endian,
//               單位依 settings 的 RGBD.DepthMapFactor), 已對齊到彩色影格。軌跡為 metric 尺度。(必要)
//   --rate R:   播放速度 (預設 1 = 依 frames.csv 時間戳即時餵幀; 0 = 不等待)。ORB-SLAM3 是為即時設計的,
//               餵太快時 LocalMapping 來不及建地圖點/插 keyframe, 追蹤會一直失敗、IMU 初始化也不穩。
//   --mask:     stdin 每張深度之後再跟一張 W*H uint8 遮罩 (非 0 = 不取特徵點: 移動中的手 / 手臂, 由 04_slam.py
//               從 02 的手部 2D 關鍵點產生), 第一輪 / 第二輪都套用 (ORBextractor::sMaskEgoCap)。
//   --no-imu:   RGB-D (不用 IMU; z 不是重力方向, 04_slam.py 之後再轉正; imu.csv 可為空)
//   --refine:   第二輪 (仿 Project Aria 的 closed-loop trajectory): 後端 (loop closing / 全域 BA) 全部結束後,
//               每一幀以第一輪的最終位姿為初值, 對「最終最佳化後的地圖」重新做特徵比對 + 位姿最佳化 (地圖固定)。
//               第一輪只有 keyframe 被 BA 修正, 一般幀是追蹤當下相對參考 keyframe 的位姿; 這一輪讓每一幀都和最終地圖一致。
//               接著做聯合全域 BA: 最大 map 的所有 keyframe + 上一步成功的所有幀 (位姿) + 地圖點一起最小化重投影誤差
//               (ORB-SLAM3 的全域 BA 只有 keyframe), 更新 keyframe / 地圖點 / 每幀位姿; 對最終地圖比對失敗的幀
//               跟著參考 keyframe 移動。--no-joint-ba 只做逐幀最佳化; --ba-iters 去 outlier 後的迭代數 (預設 10);
//               --ba-stride S: 一般幀每 S 幀取 1 幀進 BA (預設 3; 計算量約隨 1/S^3 下降), 其餘幀之後對 BA 後的地圖
//               點 (固定) 各自做位姿最佳化。環境變數 EGOCAP_BA_VERBOSE=1 印出 g2o 每次迭代的 chi2 / 耗時。
//               stdin 需要再送一次同樣的深度 (第二輪依序讀)。
//   frames.csv: frame,t      (t [s],相機時間軸;只會處理列出的幀,幀號須遞增)
//   imu.csv:    t,gx,gy,gz,ax,ay,az   (t [s] 已換算到相機時間軸, gyro [rad/s], acc [m/s^2])
// 輸出 out_dir/:
//   trajectory.txt        每幀 t ok tx ty tz qx qy qz qw (Twc, 最大 map 的世界座標, IMU 初始化後 z 朝上)
//   map_points.txt        最大 map 的地圖點 x y z (聯合 BA 後為 BA 後的位置)
//   tracking_live.txt     每幀 t state tx ty tz qx qy qz qw (TrackRGBD 當下回傳的 Twc, 未經最終最佳化)
//   trajectory_refined.txt (--refine) 每幀 t status tx ty tz qx qy qz qw n_inliers
//                         status 1 = 對最終地圖重新最佳化 (+ 聯合 BA), 2 = 匹配不足/變動過大, 保留第一輪位姿
//                         (相對參考 keyframe; 聯合 BA 移動 keyframe 時跟著移動), 0 = 沒有位姿
//   CameraTrajectory_euroc.txt / KeyFrameTrajectory_euroc.txt  (ORB-SLAM3 原生輸出, 以第一個 KF 的 IMU 為原點)

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "CameraModels/Pinhole.h"
#include "Frame.h"
#include "ImuTypes.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.h"
#include "OptimizableTypes.h"
#include "ORBextractor.h"
#include "ORBmatcher.h"
#include "Optimizer.h"
#include "System.h"
#include "Thirdparty/g2o/g2o/core/block_solver.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/robust_kernel_impl.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_dense.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_eigen.h"
#include "Thirdparty/g2o/g2o/types/types_six_dof_expmap.h"

using namespace std;

static vector<vector<double>> ReadCsv(const string &path, size_t nCols)
{
    vector<vector<double>> rows;
    ifstream f(path);
    if (!f.is_open())
    {
        cerr << "無法開啟 " << path << endl;
        exit(1);
    }
    string line;
    getline(f, line);  // header
    while (getline(f, line))
    {
        if (line.empty())
            continue;
        stringstream ss(line);
        string tok;
        vector<double> r;
        while (getline(ss, tok, ','))
            r.push_back(stod(tok));
        if (r.size() >= nCols)
            rows.push_back(r);
    }
    return rows;
}

// 讀第 fi 幀影像 (cap 依序往前讀) 與 stdin 的下一張深度 (mask 非空時再讀一張 uint8 遮罩)。失敗回傳 false。
static bool ReadFrame(cv::VideoCapture &cap, int &curFrame, int fi, cv::Mat &bgr, cv::Mat &depth, cv::Mat *mask = nullptr)
{
    bool ok = true;
    while (curFrame < fi && ok)
    {
        ok = cap.read(bgr);
        curFrame++;
    }
    if (!ok)
    {
        cerr << "讀取第 " << fi << " 幀失敗" << endl;
        return false;
    }
    const size_t nBytes = depth.total() * sizeof(uint16_t);
    if (fread(depth.data, 1, nBytes, stdin) != nBytes)
    {
        cerr << "stdin 深度資料不足 (第 " << fi << " 幀)" << endl;
        return false;
    }
    if (mask && fread(mask->data, 1, mask->total(), stdin) != mask->total())
    {
        cerr << "stdin 遮罩資料不足 (第 " << fi << " 幀)" << endl;
        return false;
    }
    if (bgr.cols != depth.cols || bgr.rows != depth.rows)
    {
        cerr << "深度 " << depth.cols << "x" << depth.rows << " 與影像 " << bgr.cols << "x" << bgr.rows << " 不符" << endl;
        exit(1);
    }
    return true;
}

static void WritePose(ostream &f, const Sophus::SE3f &Tcw)
{
    Sophus::SE3f Twc = Tcw.inverse();
    Eigen::Quaternionf q = Twc.unit_quaternion();
    Eigen::Vector3f p = Twc.translation();
    f << setprecision(9) << " " << p(0) << " " << p(1) << " " << p(2) << " " << q.x() << " " << q.y() << " " << q.z()
      << " " << q.w();
}

// 第二輪逐幀比對到最終地圖的觀測 (聯合 BA 用)
struct FrameObsEgoCap
{
    ORB_SLAM3::MapPoint *pMP;
    float u, v, ur, invSigma2;  // 去畸變像素座標; ur < 0 = 沒有深度 (單目觀測)
};

struct RefinedFrame
{
    double t;
    int status = 0;  // 1 = 對最終地圖最佳化, 2 = 保留第一輪位姿 (跟著參考 keyframe 移動), 0 = 沒有位姿
    int nInliers = 0;
    Sophus::SE3f Tcw;
    ORB_SLAM3::KeyFrame *pRefKF = nullptr;
    Sophus::SE3f Tcr;  // 相對參考 keyframe (聯合 BA 之前), keyframe 被 BA 移動時幀跟著移動
    vector<FrameObsEgoCap> obs;
};

// 固定地圖點 (觀測存在 r.obs), 只最佳化 r.Tcw (同 Optimizer::PoseOptimization, 去 outlier 後再最佳化)。回傳 inlier 數。
static int PoseOnlyOptimization(RefinedFrame &r, ORB_SLAM3::KeyFrame *pKF0)
{
    g2o::SparseOptimizer optimizer;
    auto *linearSolver = new g2o::LinearSolverDense<g2o::BlockSolver_6_3::PoseMatrixType>();
    optimizer.setAlgorithm(new g2o::OptimizationAlgorithmLevenberg(new g2o::BlockSolver_6_3(linearSolver)));
    auto *v = new g2o::VertexSE3Expmap();
    v->setEstimate(g2o::SE3Quat(r.Tcw.unit_quaternion().cast<double>(), r.Tcw.translation().cast<double>()));
    v->setId(0);
    optimizer.addVertex(v);
    vector<ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose *> vMono;
    vector<g2o::EdgeStereoSE3ProjectXYZOnlyPose *> vStereo;
    for (const FrameObsEgoCap &o : r.obs)
    {
        if (o.pMP->isBad())
            continue;
        const Eigen::Vector3d Xw = o.pMP->GetWorldPos().cast<double>();
        auto *rk = new g2o::RobustKernelHuber;
        if (o.ur < 0)
        {
            auto *e = new ORB_SLAM3::EdgeSE3ProjectXYZOnlyPose();
            e->setVertex(0, v);
            e->setMeasurement(Eigen::Vector2d(o.u, o.v));
            e->setInformation(Eigen::Matrix2d::Identity() * o.invSigma2);
            rk->setDelta(sqrt(5.991));
            e->setRobustKernel(rk);
            e->pCamera = pKF0->mpCamera;
            e->Xw = Xw;
            optimizer.addEdge(e);
            vMono.push_back(e);
        }
        else
        {
            auto *e = new g2o::EdgeStereoSE3ProjectXYZOnlyPose();
            e->setVertex(0, v);
            e->setMeasurement(Eigen::Vector3d(o.u, o.v, o.ur));
            e->setInformation(Eigen::Matrix3d::Identity() * o.invSigma2);
            rk->setDelta(sqrt(7.815));
            e->setRobustKernel(rk);
            e->fx = pKF0->fx;
            e->fy = pKF0->fy;
            e->cx = pKF0->cx;
            e->cy = pKF0->cy;
            e->bf = pKF0->mbf;
            e->Xw = Xw;
            optimizer.addEdge(e);
            vStereo.push_back(e);
        }
    }
    int nIn = 0;
    for (int it = 0; it < 2; it++)
    {
        optimizer.initializeOptimization(0);
        optimizer.optimize(10);
        nIn = 0;
        for (auto *e : vMono)
        {
            e->computeError();
            const bool in = e->chi2() <= 5.991 && e->isDepthPositive();
            e->setLevel(in ? 0 : 1);
            nIn += in;
        }
        for (auto *e : vStereo)
        {
            e->computeError();
            const bool in = e->chi2() <= 7.815 && e->isDepthPositive();
            e->setLevel(in ? 0 : 1);
            nIn += in;
        }
    }
    const g2o::SE3Quat T = v->estimate();
    r.Tcw = Sophus::SE3f(T.rotation().cast<float>(), T.translation().cast<float>());
    return nIn;
}

// 聯合全域 BA: 最大 map 的所有 keyframe + 第二輪 status 1 的幀 (每 frameStride 幀取一幀; 位姿) + 地圖點,
// 一起最小化重投影誤差。同 Optimizer::BundleAdjustment (RGB-D: 有深度的觀測用 stereo edge, 其餘 mono edge, Huber),
// 只是多了一般幀的位姿頂點與觀測; 地圖原點 keyframe 固定 (RGB-D 尺度可觀測, 只需固定 6 自由度)。
// 相鄰幀看到幾乎同一批地圖點, Schur 消去後的相機矩陣很密, 計算量約隨 (BA 內的幀密度)^3 成長, 所以抽樣;
// 沒進 BA 的幀之後對 BA 後的地圖點 (固定) 各自做位姿最佳化。結果寫回 keyframe / 地圖點 / rf。
static void JointBundleAdjustment(vector<RefinedFrame> &rf, int nIterations, int frameStride)
{
    using ORB_SLAM3::KeyFrame;
    using ORB_SLAM3::MapPoint;
    ORB_SLAM3::Map *pMap = nullptr;
    for (const RefinedFrame &r : rf)
        if (r.pRefKF)
        {
            pMap = r.pRefKF->GetMap();
            break;
        }
    if (!pMap)
        return;
    unique_lock<mutex> lock(pMap->mMutexMapUpdate);
    auto tStart = chrono::steady_clock::now();

    vector<KeyFrame *> vpKFs;
    for (KeyFrame *pKF : pMap->GetAllKeyFrames())
        if (pKF && !pKF->isBad())
            vpKFs.push_back(pKF);
    sort(vpKFs.begin(), vpKFs.end(), [](KeyFrame *a, KeyFrame *b) { return a->mnId < b->mnId; });
    if (vpKFs.empty())
        return;
    // 所有幀共用同一個相機 (同一組內參)
    KeyFrame *pKF0 = vpKFs[0];

    g2o::SparseOptimizer optimizer;
    auto *linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>();
    auto *solver = new g2o::OptimizationAlgorithmLevenberg(new g2o::BlockSolver_6_3(linearSolver));
    optimizer.setAlgorithm(solver);
    optimizer.setVerbose(false);

    auto addPose = [&](int id, const Sophus::SE3f &Tcw, bool fixed) {
        auto *v = new g2o::VertexSE3Expmap();
        v->setEstimate(g2o::SE3Quat(Tcw.unit_quaternion().cast<double>(), Tcw.translation().cast<double>()));
        v->setId(id);
        v->setFixed(fixed);
        optimizer.addVertex(v);
    };
    // keyframe 頂點; 地圖原點 keyframe 固定 (不在時固定 id 最小的)
    int id = 0;
    unordered_map<KeyFrame *, int> kfVid;
    bool hasFixed = false;
    for (KeyFrame *pKF : vpKFs)
        hasFixed |= pKF->mnId == pMap->GetInitKFid();
    for (KeyFrame *pKF : vpKFs)
    {
        addPose(id, pKF->GetPose(), hasFixed ? pKF->mnId == pMap->GetInitKFid() : pKF == pKF0);
        kfVid[pKF] = id++;
    }
    // 一般幀頂點; 和 keyframe 同一張影像的幀不另外加 (同一組觀測不重複計), 直接沿用該 keyframe
    vector<pair<double, KeyFrame *>> kfTimes;
    for (KeyFrame *pKF : vpKFs)
        kfTimes.emplace_back(pKF->mTimeStamp, pKF);
    sort(kfTimes.begin(), kfTimes.end(),
         [](const pair<double, KeyFrame *> &a, const pair<double, KeyFrame *> &b) { return a.first < b.first; });
    vector<int> frameVid(rf.size(), -1);
    vector<KeyFrame *> frameKF(rf.size(), nullptr);
    int nFrameV = 0, nCand = 0;
    for (size_t k = 0; k < rf.size(); k++)
    {
        if (rf[k].status != 1)
            continue;
        auto it = lower_bound(kfTimes.begin(), kfTimes.end(), make_pair(rf[k].t - 1e-4, (KeyFrame *)nullptr),
                              [](const pair<double, KeyFrame *> &a, const pair<double, KeyFrame *> &b) {
                                  return a.first < b.first;
                              });
        if (it != kfTimes.end() && fabs(it->first - rf[k].t) < 1e-4)
        {
            frameKF[k] = it->second;
            continue;
        }
        if (nCand++ % frameStride != 0)
            continue;
        addPose(id, rf[k].Tcw, false);
        frameVid[k] = id++;
        nFrameV++;
    }

    // 地圖點頂點 (有觀測時才加, marginalized) 與觀測邊
    unordered_map<MapPoint *, int> mpVid;
    auto pointVid = [&](MapPoint *pMP) {
        auto it = mpVid.find(pMP);
        if (it != mpVid.end())
            return it->second;
        auto *v = new g2o::VertexSBAPointXYZ();
        v->setEstimate(pMP->GetWorldPos().cast<double>());
        v->setId(id);
        v->setMarginalized(true);
        optimizer.addVertex(v);
        mpVid[pMP] = id;
        return id++;
    };
    const float thHuber2D = sqrt(5.99), thHuber3D = sqrt(7.815);
    vector<ORB_SLAM3::EdgeSE3ProjectXYZ *> vMono;
    vector<g2o::EdgeStereoSE3ProjectXYZ *> vStereo;
    vector<int> vMonoFrame, vStereoFrame;  // 所屬的 rf index (-1 = keyframe 的觀測)
    auto addObs = [&](MapPoint *pMP, int poseVid, float u, float v, float ur, float invSigma2, int frame) {
        const int pv = pointVid(pMP);
        if (ur < 0)
        {
            auto *e = new ORB_SLAM3::EdgeSE3ProjectXYZ();
            e->setVertex(0, optimizer.vertex(pv));
            e->setVertex(1, optimizer.vertex(poseVid));
            e->setMeasurement(Eigen::Vector2d(u, v));
            e->setInformation(Eigen::Matrix2d::Identity() * invSigma2);
            auto *rk = new g2o::RobustKernelHuber;
            rk->setDelta(thHuber2D);
            e->setRobustKernel(rk);
            e->pCamera = pKF0->mpCamera;
            optimizer.addEdge(e);
            vMono.push_back(e);
            vMonoFrame.push_back(frame);
        }
        else
        {
            auto *e = new g2o::EdgeStereoSE3ProjectXYZ();
            e->setVertex(0, optimizer.vertex(pv));
            e->setVertex(1, optimizer.vertex(poseVid));
            e->setMeasurement(Eigen::Vector3d(u, v, ur));
            e->setInformation(Eigen::Matrix3d::Identity() * invSigma2);
            auto *rk = new g2o::RobustKernelHuber;
            rk->setDelta(thHuber3D);
            e->setRobustKernel(rk);
            e->fx = pKF0->fx;
            e->fy = pKF0->fy;
            e->cx = pKF0->cx;
            e->cy = pKF0->cy;
            e->bf = pKF0->mbf;
            optimizer.addEdge(e);
            vStereo.push_back(e);
            vStereoFrame.push_back(frame);
        }
    };
    for (KeyFrame *pKF : vpKFs)
    {
        const vector<MapPoint *> vpMPs = pKF->GetMapPointMatches();
        for (size_t i = 0; i < vpMPs.size(); i++)
        {
            MapPoint *pMP = vpMPs[i];
            if (!pMP || pMP->isBad() || pMP->GetMap() != pMap)
                continue;
            const cv::KeyPoint &kp = pKF->mvKeysUn[i];
            addObs(pMP, kfVid[pKF], kp.pt.x, kp.pt.y, pKF->mvuRight[i], pKF->mvInvLevelSigma2[kp.octave], -1);
        }
    }
    for (size_t k = 0; k < rf.size(); k++)
    {
        if (frameVid[k] < 0)
            continue;
        for (const FrameObsEgoCap &o : rf[k].obs)
            if (!o.pMP->isBad() && o.pMP->GetMap() == pMap)
                addObs(o.pMP, frameVid[k], o.u, o.v, o.ur, o.invSigma2, (int)k);
    }
    const size_t nKFEdges = count(vMonoFrame.begin(), vMonoFrame.end(), -1) +
                            count(vStereoFrame.begin(), vStereoFrame.end(), -1);
    cout << "[joint BA] keyframes " << vpKFs.size() << ", 一般幀 " << nFrameV << " (每 " << frameStride << " 幀取 1)" << ", 地圖點 " << mpVid.size()
         << ", 觀測 " << vMono.size() + vStereo.size() << " (keyframe " << nKFEdges << ")" << endl;

    // 先最佳化 5 次, 去掉 outlier (同 ORB-SLAM3 的卡方門檻) 後再最佳化 nIterations 次
    optimizer.initializeOptimization();
    optimizer.computeActiveErrors();
    const double chi2Start = optimizer.activeRobustChi2();
    optimizer.optimize(5);
    size_t nOut = 0;
    for (auto *e : vMono)
        if (e->chi2() > 5.991 || !e->isDepthPositive())
        {
            e->setLevel(1);
            nOut++;
        }
    for (auto *e : vStereo)
        if (e->chi2() > 7.815 || !e->isDepthPositive())
        {
            e->setLevel(1);
            nOut++;
        }
    optimizer.initializeOptimization(0);
    optimizer.setVerbose(getenv("EGOCAP_BA_VERBOSE") != nullptr);
    optimizer.optimize(nIterations);
    optimizer.computeActiveErrors();
    cout << "[joint BA] robust chi2 " << chi2Start << " -> " << optimizer.activeRobustChi2() << ", outlier 觀測 " << nOut
         << ", " << chrono::duration<double>(chrono::steady_clock::now() - tStart).count() << " s" << endl;

    // 每幀最終 inlier 數 (太少代表該幀的位姿不可靠, 改回跟著參考 keyframe)
    vector<int> nIn(rf.size(), 0);
    for (size_t i = 0; i < vMono.size(); i++)
        if (vMonoFrame[i] >= 0 && vMono[i]->level() == 0 && vMono[i]->chi2() <= 5.991 && vMono[i]->isDepthPositive())
            nIn[vMonoFrame[i]]++;
    for (size_t i = 0; i < vStereo.size(); i++)
        if (vStereoFrame[i] >= 0 && vStereo[i]->level() == 0 && vStereo[i]->chi2() <= 7.815 &&
            vStereo[i]->isDepthPositive())
            nIn[vStereoFrame[i]]++;

    auto poseOf = [&](int vid) {
        const g2o::SE3Quat T = static_cast<g2o::VertexSE3Expmap *>(optimizer.vertex(vid))->estimate();
        return Sophus::SE3f(T.rotation().cast<float>(), T.translation().cast<float>());
    };
    vector<float> dKF;
    for (KeyFrame *pKF : vpKFs)
    {
        const Sophus::SE3f T = poseOf(kfVid[pKF]);
        dKF.push_back((T.inverse().translation() - pKF->GetPoseInverse().translation()).norm());
        pKF->SetPose(T);
    }
    for (auto &kv : mpVid)
        kv.first->SetWorldPos(
            static_cast<g2o::VertexSBAPointXYZ *>(optimizer.vertex(kv.second))->estimate().cast<float>());
    for (auto &kv : mpVid)
        kv.first->UpdateNormalAndDepth();

    int nFallback = 0, nPoseOnly = 0;
    auto tPose = chrono::steady_clock::now();
    for (size_t k = 0; k < rf.size(); k++)
    {
        RefinedFrame &r = rf[k];
        if (frameKF[k])
            r.Tcw = frameKF[k]->GetPose();
        else if (frameVid[k] >= 0 && nIn[k] >= 15)
        {
            r.Tcw = poseOf(frameVid[k]);
            r.nInliers = nIn[k];
        }
        else if (r.status == 1 && frameVid[k] < 0)
        {
            // 沒進 BA 的幀: 以參考 keyframe 的 BA 修正量帶過去的位姿為初值, 對 BA 後的地圖點做位姿最佳化
            const Sophus::SE3f Tinit = r.Tcr * r.pRefKF->GetPose();
            r.Tcw = Tinit;
            const int n = PoseOnlyOptimization(r, pKF0);
            const Sophus::SE3f dT = r.Tcw * Tinit.inverse();
            if (n >= 15 && dT.translation().norm() < 0.05f && dT.so3().log().norm() < 3.0f * M_PI / 180.0f)
            {
                r.nInliers = n;
                nPoseOnly++;
            }
            else
            {
                r.Tcw = Tinit;
                r.status = 2;
                nFallback++;
            }
        }
        else if (r.status != 0)
        {
            if (r.status == 1)
                nFallback++;
            r.status = 2;
            r.Tcw = r.Tcr * r.pRefKF->GetPose();
        }
    }
    if (!dKF.empty())
    {
        nth_element(dKF.begin(), dKF.begin() + dKF.size() / 2, dKF.end());
        const float med = dKF[dKF.size() / 2];
        cout << "[joint BA] keyframe 位置修正中位數 " << med * 1e3f << " mm, 最大 "
             << *max_element(dKF.begin(), dKF.end()) * 1e3f << " mm; BA 後 inlier 不足改跟參考 keyframe 的幀 "
             << nFallback << endl;
    }
    cout << "[joint BA] 沒進 BA 的幀對 BA 後地圖做位姿最佳化 " << nPoseOnly << " 幀, "
         << chrono::duration<double>(chrono::steady_clock::now() - tPose).count() << " s" << endl;
}

// 第二輪: 每幀以第一輪最終位姿為初值, 對最終地圖 (固定) 重新比對 + 位姿最佳化; jointBA 時再把 keyframe + 所有幀
// + 地圖點一起做全域 BA (JointBundleAdjustment), 地圖點更新後重寫 mapPointsPath。
static void RefinePass(ORB_SLAM3::System &SLAM, const string &settings, const string &video,
                       const vector<vector<double>> &frames, size_t nFrames, int W, int H, const string &outPath,
                       bool jointBA, int baIterations, int baStride, const string &mapPointsPath, bool useMask)
{
    cv::FileStorage fs(settings, cv::FileStorage::READ);
    const float fx = fs["Camera1.fx"].real(), fy = fs["Camera1.fy"].real();
    const float cx = fs["Camera1.cx"].real(), cy = fs["Camera1.cy"].real();
    vector<float> dist = {(float)fs["Camera1.k1"].real(), (float)fs["Camera1.k2"].real(),
                          (float)fs["Camera1.p1"].real(), (float)fs["Camera1.p2"].real()};
    if (!fs["Camera1.k3"].empty())
        dist.push_back(fs["Camera1.k3"].real());
    const float b = fs["Stereo.b"].real(), thDepth = fs["Stereo.ThDepth"].real();
    const float depthFactor = fs["RGBD.DepthMapFactor"].real();
    // 與 Tracking 相同的 ORB 參數 (地圖點的金字塔層級才對得上)
    ORB_SLAM3::ORBextractor extractor((int)fs["ORBextractor.nFeatures"], fs["ORBextractor.scaleFactor"].real(),
                                      (int)fs["ORBextractor.nLevels"], (int)fs["ORBextractor.iniThFAST"],
                                      (int)fs["ORBextractor.minThFAST"]);
    ORB_SLAM3::Pinhole camera(vector<float>{fx, fy, cx, cy});
    cv::Mat K = (cv::Mat_<float>(3, 3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
    cv::Mat D(dist.size(), 1, CV_32F, dist.data());
    const float bf = b * fx, thDepthM = b * thDepth;

    // 第一輪最終位姿 (依時間對到 frames.csv)
    vector<ORB_SLAM3::System::FramePoseEgoCap> poses = SLAM.GetFramePosesEgoCap();
    size_t ip = 0;

    cv::VideoCapture cap(video);
    ORB_SLAM3::ORBmatcher matcher(0.8);
    int curFrame = -1, nRefined = 0, nKept = 0;
    vector<RefinedFrame> rf;
    cv::Mat bgr, gray, depth(H, W, CV_16UC1), depthF, mask(H, W, CV_8UC1);
    auto tStart = chrono::steady_clock::now();
    for (size_t k = 0; k < nFrames; k++)
    {
        const int fi = (int)frames[k][0];
        const double t = frames[k][1];
        if (!ReadFrame(cap, curFrame, fi, bgr, depth, useMask ? &mask : nullptr))
            break;
        ORB_SLAM3::ORBextractor::sMaskEgoCap = useMask ? mask : cv::Mat();
        while (ip < poses.size() && poses[ip].t < t - 1e-4)
            ip++;
        rf.emplace_back();
        RefinedFrame &r = rf.back();
        r.t = t;
        if (!(ip < poses.size() && fabs(poses[ip].t - t) < 1e-4 && poses[ip].ok))
            continue;
        const Sophus::SE3f Tprior = poses[ip].Tcw;
        ORB_SLAM3::KeyFrame *pRefKF = poses[ip].pRefKF;

        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        depth.convertTo(depthF, CV_32F, 1.0 / depthFactor);
        ORB_SLAM3::Frame F(gray, depthF, t, &extractor, nullptr, K, D, bf, thDepthM, &camera);
        F.SetPose(Tprior);

        // 局部地圖 = 參考 keyframe 與共視最多的 keyframes 的地圖點 (同 Tracking::TrackLocalMap 的概念)
        vector<ORB_SLAM3::KeyFrame *> vKFs = pRefKF->GetBestCovisibilityKeyFrames(30);
        vKFs.push_back(pRefKF);
        set<ORB_SLAM3::MapPoint *> sMPs;
        for (ORB_SLAM3::KeyFrame *pKF : vKFs)
        {
            if (pKF->isBad())
                continue;
            for (ORB_SLAM3::MapPoint *pMP : pKF->GetMapPointMatches())
                if (pMP && !pMP->isBad())
                    sMPs.insert(pMP);
        }
        vector<ORB_SLAM3::MapPoint *> vMPs;
        for (ORB_SLAM3::MapPoint *pMP : sMPs)
            if (F.isInFrustum(pMP, 0.5))
                vMPs.push_back(pMP);

        int nIn = 0;
        bool accept = false;
        if (F.N > 0 && matcher.SearchByProjection(F, vMPs, 3) >= 20)
        {
            nIn = ORB_SLAM3::Optimizer::PoseOptimization(&F);
            const Sophus::SE3f dT = F.GetPose() * Tprior.inverse();
            // 初值已是閉環後的位姿, 修正量應該很小; 太大代表錯誤收斂
            accept = nIn >= 30 && dT.translation().norm() < 0.10f && dT.so3().log().norm() < 5.0f * M_PI / 180.0f;
        }
        r.pRefKF = pRefKF;
        r.nInliers = nIn;
        if (accept)
        {
            r.status = 1;
            r.Tcw = F.GetPose();
            nRefined++;
            if (jointBA)
                for (int i = 0; i < F.N; i++)
                {
                    ORB_SLAM3::MapPoint *pMP = F.mvpMapPoints[i];
                    if (!pMP || F.mvbOutlier[i])
                        continue;
                    const cv::KeyPoint &kp = F.mvKeysUn[i];
                    r.obs.push_back({pMP, kp.pt.x, kp.pt.y, F.mvuRight[i], F.mvInvLevelSigma2[kp.octave]});
                }
        }
        else
        {
            r.status = 2;
            r.Tcw = Tprior;
            nKept++;
        }
        r.Tcr = r.Tcw * pRefKF->GetPose().inverse();

        if ((k + 1) % 200 == 0 || k + 1 == nFrames)
        {
            double el = chrono::duration<double>(chrono::steady_clock::now() - tStart).count();
            cout << "  [refine] " << k + 1 << "/" << nFrames << "  " << (k + 1) / el << " fps" << endl;
        }
    }
    cout << "[refine] 逐幀重新最佳化 " << nRefined << " 幀, 保留第一輪位姿 " << nKept << " 幀" << endl;

    if (jointBA && nRefined > 0)
    {
        JointBundleAdjustment(rf, baIterations, max(1, baStride));
        // 地圖點已更新: 重寫 map_points.txt (同 SaveTrajectoryEgoCap 的格式)
        ORB_SLAM3::Map *pMap = nullptr;
        for (const RefinedFrame &r : rf)
            if (r.pRefKF)
            {
                pMap = r.pRefKF->GetMap();
                break;
            }
        ofstream fp(mapPointsPath);
        fp << fixed << setprecision(5);
        for (ORB_SLAM3::MapPoint *pMP : pMap->GetAllMapPoints())
            if (pMP && !pMP->isBad())
            {
                Eigen::Vector3f p = pMP->GetWorldPos();
                fp << p(0) << " " << p(1) << " " << p(2) << endl;
            }
    }

    ofstream out(outPath);
    out << fixed << "# t status tx ty tz qx qy qz qw n_inliers   (Twc; status 1 = 對最終地圖重新最佳化"
        << (jointBA ? " + 聯合全域 BA" : "") << ", 2 = 保留第一輪位姿 (相對參考 keyframe), 0 = 沒有位姿)" << endl;
    for (const RefinedFrame &r : rf)
    {
        out << setprecision(6) << r.t << " " << r.status;
        if (r.status == 0)
            out << " nan nan nan nan nan nan nan";
        else
            WritePose(out, r.Tcw);
        out << " " << r.nInliers << endl;
    }
    cout << "[refine] -> " << outPath << endl;
}
int main(int argc, char **argv)
{
    if (argc < 7)
    {
        cerr << "用法: egocap_slam settings.yaml ORBvoc.txt video.mp4 frames.csv imu.csv out_dir --rgbd W H [--no-viewer] [--rate R] [--no-imu] [--mask] [--refine [--no-joint-ba] [--ba-iters N] [--ba-stride S]]"
             << endl;
        return 1;
    }
    const string settings = argv[1], vocab = argv[2], video = argv[3], framesCsv = argv[4], imuCsv = argv[5];
    const string outDir = argv[6];
    bool useViewer = true;
    double rate = 1.0;
    bool useImu = true;
    bool refine = false, jointBA = true, useMask = false;
    int baIters = 10, baStride = 3;
    int depthW = 0, depthH = 0;
    for (int i = 7; i < argc; i++)
    {
        if (string(argv[i]) == "--rgbd" && i + 2 < argc)
        {
            depthW = stoi(argv[i + 1]);
            depthH = stoi(argv[i + 2]);
            i += 2;
        }
        else if (string(argv[i]) == "--no-viewer")
            useViewer = false;
        else if (string(argv[i]) == "--no-imu")
            useImu = false;
        else if (string(argv[i]) == "--mask")
            useMask = true;
        else if (string(argv[i]) == "--refine")
            refine = true;
        else if (string(argv[i]) == "--no-joint-ba")
            jointBA = false;
        else if (string(argv[i]) == "--ba-iters" && i + 1 < argc)
            baIters = stoi(argv[++i]);
        else if (string(argv[i]) == "--ba-stride" && i + 1 < argc)
            baStride = stoi(argv[++i]);
        else if (string(argv[i]) == "--rate" && i + 1 < argc)
            rate = stod(argv[++i]);
    }
    if (depthW <= 0 || depthH <= 0)
    {
        cerr << "需要 --rgbd W H (深度由 stdin 輸入)" << endl;
        return 1;
    }

    vector<vector<double>> frames = ReadCsv(framesCsv, 2);
    vector<vector<double>> imu = ReadCsv(imuCsv, 7);
    if (frames.empty() || (useImu && imu.empty()))
    {
        cerr << "frames.csv 或 imu.csv 是空的" << endl;
        return 1;
    }
    cout << "幀數 " << frames.size() << ", IMU " << (useImu ? imu.size() : 0) << " 筆" << (useMask ? ", 手部遮罩" : "") << endl;

    cv::VideoCapture cap(video);
    if (!cap.isOpened())
    {
        cerr << "無法開啟影片 " << video << endl;
        return 1;
    }

    ORB_SLAM3::System SLAM(vocab, settings, useImu ? ORB_SLAM3::System::IMU_RGBD : ORB_SLAM3::System::RGBD, useViewer);
    const float imageScale = SLAM.GetImageScale();

    ofstream live(outDir + "/tracking_live.txt");
    live << fixed << "# t state tx ty tz qx qy qz qw   (Track* 回傳的 Twc)" << endl;

    // 第一幀之前的 IMU 不用
    size_t iImu = 0;
    const double t0 = frames[0][1];
    while (iImu < imu.size() && imu[iImu][0] <= t0)
        iImu++;

    int curFrame = -1;
    size_t nDone = 0;
    cv::Mat bgr, gray, depth(depthH, depthW, CV_16UC1), mask(depthH, depthW, CV_8UC1), maskIn;
    auto tStart = chrono::steady_clock::now();
    for (size_t k = 0; k < frames.size(); k++)
    {
        const int fi = (int)frames[k][0];
        const double t = frames[k][1];
        // 每個 frames.csv 列依序讀一張深度
        if (!ReadFrame(cap, curFrame, fi, bgr, depth, useMask ? &mask : nullptr))
        {
            cerr << "提前結束" << endl;
            break;
        }
        nDone = k + 1;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        cv::Mat depthIn = depth;
        if (imageScale != 1.f)
        {
            cv::resize(gray, gray, cv::Size(gray.cols * imageScale, gray.rows * imageScale));
            cv::resize(depth, depthIn, gray.size(), 0, 0, cv::INTER_NEAREST);
        }
        if (useMask)
        {
            maskIn = mask;
            if (imageScale != 1.f)
                cv::resize(mask, maskIn, gray.size(), 0, 0, cv::INTER_NEAREST);
            ORB_SLAM3::ORBextractor::sMaskEgoCap = maskIn;
        }

        vector<ORB_SLAM3::IMU::Point> vImu;
        while (iImu < imu.size() && imu[iImu][0] <= t)
        {
            const vector<double> &m = imu[iImu];
            vImu.push_back(ORB_SLAM3::IMU::Point(m[4], m[5], m[6], m[1], m[2], m[3], m[0]));
            iImu++;
        }

        if (rate > 0)  // 依時間戳即時餵幀 (同 ORB-SLAM3 EuRoC 範例)
            this_thread::sleep_until(tStart + chrono::duration_cast<chrono::steady_clock::duration>(
                                                   chrono::duration<double>((t - t0) / rate)));
        Sophus::SE3f Tcw = useImu ? SLAM.TrackRGBD(gray, depthIn, t, vImu) : SLAM.TrackRGBD(gray, depthIn, t);
        const int state = SLAM.GetTrackingState();
        live << setprecision(6) << t << " " << state;
        if (state == 2)  // Tracking::OK
            WritePose(live, Tcw);
        else
            live << " nan nan nan nan nan nan nan";
        live << endl;

        if ((k + 1) % 100 == 0 || k + 1 == frames.size())
        {
            double el = chrono::duration<double>(chrono::steady_clock::now() - tStart).count();
            cout << "  " << k + 1 << "/" << frames.size() << "  " << (k + 1) / el << " fps  state " << state << endl;
        }
    }
    live.close();

    SLAM.Shutdown();
    if (!SLAM.WaitForBackendEgoCap(600.0))
        cerr << "[warn] 後端 (LocalMapping / LoopClosing / 全域 BA) 600 s 內沒有結束, 直接輸出目前結果" << endl;
    SLAM.SaveTrajectoryEgoCap(outDir + "/trajectory.txt", outDir + "/map_points.txt");
    // 所有 map 都沒有 keyframe 時 ORB-SLAM3 的 SaveTrajectoryEuRoC 會用到未初始化指標而 segfault
    int nKFs = 0;
    {
        ifstream f(outDir + "/trajectory.txt");
        string h;
        getline(f, h);
        size_t p = h.find("keyframes ");
        if (p != string::npos) nKFs = atoi(h.c_str() + p + 10);
    }
    if (nKFs > 0)
    {
        SLAM.SaveTrajectoryEuRoC(outDir + "/CameraTrajectory_euroc.txt");
        SLAM.SaveKeyFrameTrajectoryEuRoC(outDir + "/KeyFrameTrajectory_euroc.txt");
    }
    else
        cout << "沒有任何 keyframe, 略過 EuRoC 軌跡輸出" << endl;
    if (refine && nKFs > 0 && nDone == frames.size())
    {
        cout << "第二輪: 每幀對最終地圖重新最佳化位姿" << (jointBA ? " + keyframe/所有幀/地圖點聯合全域 BA" : "") << endl;
        RefinePass(SLAM, settings, video, frames, nDone, depthW, depthH, outDir + "/trajectory_refined.txt", jointBA,
                   baIters, baStride, outDir + "/map_points.txt", useMask);
    }
    else if (refine)
        cout << "[refine] 第一輪沒有 keyframe 或沒跑完, 略過第二輪" << endl;
    cout << "完成 -> " << outDir << endl;
    // ORB-SLAM3 的 Shutdown() 不會停 Pangolin viewer 執行緒 (原始碼已註解掉), 正常 return 時 viewer 仍在繪圖,
    // 析構全域/靜態物件會 segfault (--viewer 時 return code -11)。結果都已寫入檔案, 直接結束、略過析構。
    cout.flush();
    cerr.flush();
    std::_Exit(0);
}
