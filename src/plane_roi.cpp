#include <vector>
#include <pcl/filters/passthrough.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/features/boundary.h>
#include <pcl/features/normal_3d.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/conditional_removal.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <algorithm>
#include <opencv2/aruco.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <pcl/registration/transformation_estimation_svd.h>

#include "data_preprocess.h"

using namespace std;
using namespace cv;
using namespace pcl;

#define TARGET_NUM_CIRCLES 4
#define DEBUG 1
#define GEOMETRY_TOLERANCE 0.06


void sortCenters(const pcl::PointCloud<pcl::PointXYZ>::Ptr& input, pcl::PointCloud<pcl::PointXYZ>::Ptr& output, const Eigen::Vector3f& world_up, int x_sign = 0)
{
    if (input->size() != 4)
    {
        std::cerr << "[sortCenters] Need exactly 4 points, got " << input->size() << std::endl;
        return;
    }
    Eigen::Vector3f centroid(0, 0, 0);
    for (const auto& p : *input)
        centroid += Eigen::Vector3f(p.x, p.y, p.z);
    centroid /= 4.0f;
    int   up_axis = 0;
    float max_abs = 0.0f;
    for (int i = 0; i < 3; ++i)
    {
        if (std::fabs(world_up[i]) > max_abs)
        {
            max_abs  = std::fabs(world_up[i]);
            up_axis  = i;
        }
    }
    bool up_is_positive = (world_up[up_axis] > 0.0f);
    Eigen::Vector3f spread(0, 0, 0);
    for (const auto& p : *input)
    {
        Eigen::Vector3f d = Eigen::Vector3f(p.x, p.y, p.z) - centroid;
        for (int i = 0; i < 3; ++i)
            spread[i] += d[i] * d[i];
    }
    spread[up_axis] = -1.0f;

    int lr_axis = 0;
    float max_spread = -1.0f;
    for (int i = 0; i < 3; ++i)
    {
        if (spread[i] > max_spread)
        {
            max_spread = spread[i];
            lr_axis    = i;
        }
    }
    bool right_is_positive;
    if (x_sign != 0)
    {
        right_is_positive = (x_sign > 0);
    }
    else
    {
        right_is_positive = true;
    }

    output->clear();
    output->resize(4);
    std::vector<bool> filled(4, false);

    for (const auto& p : *input)
    {
        Eigen::Vector3f d = Eigen::Vector3f(p.x, p.y, p.z) - centroid;

        bool is_upper = up_is_positive  ? (d[up_axis] > 0) : (d[up_axis] < 0);
        bool is_right = right_is_positive ? (d[lr_axis] > 0) : (d[lr_axis] < 0);

        int slot = -1;
        if (!is_right &&  is_upper) slot = 0;  // 左上
        if ( is_right &&  is_upper) slot = 1;  // 右上
        if ( is_right && !is_upper) slot = 2;  // 右下
        if (!is_right && !is_upper) slot = 3;  // 左下

        if (slot >= 0)
        {
            output->points[slot] = p;
            filled[slot] = true;
        }
    }

    const char* slot_name[] = {"左上", "右上", "右下", "左下"};
    bool all_filled = true;
    for (int i = 0; i < 4; ++i)
    {
        if (!filled[i])
        {
            std::cerr << "[sortCenters] slot[" << i << "]("
                      << slot_name[i] << ") is empty! "
                      << "Two circles may be in the same quadrant."
                      << std::endl;
            all_filled = false;
        }
    }

    if (all_filled)
    {
        auto dist = [](const pcl::PointXYZ& a, const pcl::PointXYZ& b)
        {
            float dx = a.x-b.x, dy = a.y-b.y, dz = a.z-b.z;
            return std::sqrt(dx*dx + dy*dy + dz*dz);
        };
        float w_top    = dist(output->points[0], output->points[1]);
        float w_bottom = dist(output->points[3], output->points[2]);
        float h_left   = dist(output->points[0], output->points[3]);
        float h_right  = dist(output->points[1], output->points[2]);
        std::cout << "[sortCenters] Geometry: "
                  << "w_top="    << std::fixed << std::setprecision(4) << w_top
                  << " w_bot="   << w_bottom
                  << " h_left="  << h_left
                  << " h_right=" << h_right
                  << std::endl;
    }
}

void alignPointCloud(const pcl::PointCloud<pcl::PointXYZ>::Ptr& in, pcl::PointCloud<pcl::PointXYZ>::Ptr& out, const Eigen::Matrix4f& T)
{
    out->clear();
    for (const auto& p : in->points)
    {
        Eigen::Vector4f h(p.x, p.y, p.z, 1.0f);
        Eigen::Vector4f r = T * h;
        out->push_back(pcl::PointXYZ(r(0), r(1), r(2)));
    }

    return;
}

double computeRMSE(const pcl::PointCloud<pcl::PointXYZ>::Ptr& c1, const pcl::PointCloud<pcl::PointXYZ>::Ptr& c2)
{
    if (c1->size() != c2->size()) return -1.0;

    double sum = 0.0;
    for (size_t i = 0; i < c1->size(); ++i)
    {
        double dx = c1->points[i].x - c2->points[i].x;
        double dy = c1->points[i].y - c2->points[i].y;
        double dz = c1->points[i].z - c2->points[i].z;
        sum += dx*dx + dy*dy + dz*dz;
    }
    return std::sqrt(sum / c1->size());
}

float computeReprojRMSE(const pcl::PointCloud<pcl::PointXYZ>::Ptr& lidar_centers, const pcl::PointCloud<pcl::PointXYZ>::Ptr& qr_centers,
                        const Eigen::Matrix4f& T, const cv::Mat& K, const cv::Mat& D, bool verbose = false)
{
    float sum_sq = 0.0f;
    int n = (int)lidar_centers->size();
    for (int i = 0; i < n; i++)
    {
        //lidar centers → camera → pixel
        Eigen::Vector4f pl(lidar_centers->points[i].x,
                        lidar_centers->points[i].y,
                        lidar_centers->points[i].z, 1.0f);
        Eigen::Vector4f pc = T * pl;
        std::vector<cv::Point3f> lpt = {cv::Point3f(pc(0), pc(1), pc(2))};
        std::vector<cv::Point2f> lpx;
        cv::projectPoints(lpt, cv::Vec3d(0,0,0), cv::Vec3d(0,0,0), K, D, lpx);
        // QR centers（camera）→ pixel
        std::vector<cv::Point3f> qpt = {cv::Point3f(qr_centers->points[i].x, qr_centers->points[i].y, qr_centers->points[i].z)};
        std::vector<cv::Point2f> qpx;
        cv::projectPoints(qpt, cv::Vec3d(0,0,0), cv::Vec3d(0,0,0), K, D, qpx);
        float du = lpx[0].x - qpx[0].x;
        float dv = lpx[0].y - qpx[0].y;
        float err = std::sqrt(du*du + dv*dv);
        sum_sq += err * err;
        if (verbose)
        {
            std::string pfx = " Circle[" + std::to_string(i) + "]";
            RCLCPP_INFO(rclcpp::get_logger("Reprojection"), "%s QR:(%f, %f), LiDAR:(%f, %f), Errpr: %f px", pfx.c_str(), qpx[0].x, qpx[0].y, lpx[0].x, lpx[0].y, err);
        }
    }
    return std::sqrt(sum_sq / n);
}

void projectPointCloudToImage(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud, const Eigen::Matrix4f& T, const cv::Mat& K, const cv::Mat& D, const cv::Mat& image, pcl::PointCloud<pcl::PointXYZRGB>::Ptr& out)
{
    out->clear(); out->reserve(cloud->size());
    cv::Mat undist;
    cv::undistort(image, undist, K, D);
    cv::Mat rvec = cv::Mat::zeros(3,1,CV_32F);
    cv::Mat tvec = cv::Mat::zeros(3,1,CV_32F);
    cv::Mat zD   = cv::Mat::zeros(5,1,CV_32F);
    std::vector<cv::Point3f> op(1); std::vector<cv::Point2f> ip(1);
    for (const auto& p : *cloud)
    {
        Eigen::Vector4f h(p.x,p.y,p.z,1.f); Eigen::Vector4f r = T*h;

        if (r(2) < 0) continue;

        op[0] = cv::Point3f(r(0),r(1),r(2));
        cv::projectPoints(op, rvec, tvec, K, zD, ip);
        int u=(int)ip[0].x, v=(int)ip[0].y;
        if (u>=0 && u<undist.cols && v>=0 && v<undist.rows)
        {
            cv::Vec3b c = undist.at<cv::Vec3b>(v,u);
            pcl::PointXYZRGB cp;
            cp.x=r(0); cp.y=r(1); cp.z=r(2);
            cp.r=c[2]; cp.g=c[1]; cp.b=c[0];
            out->push_back(cp);
        }
    }

    return;
}


class Square
{
    pcl::PointXYZ _center;
    std::vector<pcl::PointXYZ> _cands;
    float _w, _h, _diag;
public:
    Square(std::vector<pcl::PointXYZ> c, float w, float h) : _cands(c), _w(w), _h(h), _diag(sqrt(w*w+h*h))
    {
        for (auto& p:c){_center.x+=p.x;_center.y+=p.y;_center.z+=p.z;}
        _center.x/=c.size();_center.y/=c.size();_center.z/=c.size();
    }

    float dist(pcl::PointXYZ a,pcl::PointXYZ b)
    {
        return sqrt(pow(a.x-b.x, 2)+pow(a.y-b.y, 2)+pow(a.z-b.z, 2));
    }

    bool is_valid()
    {
        auto cc = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        for (auto& p:_cands)
        {
            cc->push_back(p);
            float d=dist(_center,p);
            if(fabs(d-_diag/2.) / (_diag/2.) > GEOMETRY_TOLERANCE) return false;
        }
        auto sc = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        Eigen::Vector3f world_up_camera(0, -1, 0);
        sortCenters(cc,sc, world_up_camera);
        float perim=0;
        for(int i=0;i < (int)sc->size();i++)
        {
            float d=dist(sc->points[i], sc->points[(i+1) % sc->size()]);
            if(i%2)
            {
                if(fabs(d-_h) / _h > GEOMETRY_TOLERANCE)
                    return false;
            }
            else
            {
                if(fabs(d-_w) / _w > GEOMETRY_TOLERANCE)
                    return false;
            }
            perim+=d;
        }

        if(fabs((perim- 2*_w - 2*_h) / (2*_w + 2*_h)) > GEOMETRY_TOLERANCE)
            return false;

        return true;
    }
};


class QRDetector
{
private:
    double marker_size_, delta_width_qr_center_, delta_height_qr_center_;
    double delta_width_circles_, delta_height_circles_;
    int min_detected_markers_;
    cv::Ptr<cv::aruco::Dictionary> dictionary_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr centers_cloud;
public:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr qr_pub_;
    cv::Mat imageCopy_;
    cv::Mat cameraMatrix_;
    cv::Mat distCoeffs_;

    QRDetector(std::shared_ptr<rclcpp::Node> node) : centers_cloud(new pcl::PointCloud<pcl::PointXYZ>)
    {
        marker_size_            = 0.16;
        delta_width_qr_center_  = 0.55;
        delta_height_qr_center_ = 0.35;
        delta_width_circles_    = 0.50;
        delta_height_circles_   = 0.40;
        min_detected_markers_   = 4;
        //05r
        // cameraMatrix_ = (cv::Mat_<float>(3, 3) << 1071.73, 0,       956.235,
        //                                           0,       1076.8,  515.653,
        //                                           0,       0,       1);                         
        // distCoeffs_ = (cv::Mat_<float>(1, 5) << -0.320786, 0.074923, 0.001235, 0.000774, 0);
        //05l
        // cameraMatrix_ = (cv::Mat_<float>(3, 3) << 1059.816370, 0,           952.152298,
        //                                           0,           1061.429476, 520.431992,
        //                                           0,           0,           1);
        // distCoeffs_ = (cv::Mat_<float>(1, 5) << -0.304725, 0.063215, 0.002179, 0.000366, 0);
        //03r
        // cameraMatrix_ = (cv::Mat_<float>(3, 3) << 1098.27, 0,       945.133,
        //                                           0,       1101.61, 513.478,
        //                                           0,       0,       1);
        // distCoeffs_ = (cv::Mat_<float>(1, 5) << -0.323279, 0.073351, 0.004302, 0.000857, 0);
        //03l
        cameraMatrix_ = (cv::Mat_<float>(3, 3) << 1043.027766, 0,           940.218485,
                                                  0,           1044.010497, 503.313322,
                                                  0,           0,           1);
        distCoeffs_ = (cv::Mat_<float>(1, 5) << -0.310556, 0.068079, 0.002681, 0.000702, 0);
        // Initialize QR dictionary
        dictionary_ = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_250);
        qr_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("qr_cloud", 1);
    }

    Point2f projectPointDist(cv::Point3f pt_cv, const Mat intrinsics, const Mat distCoeffs) 
    {
        vector<Point3f> input{pt_cv};
        vector<Point2f> projectedPoints;
        projectedPoints.resize(1);
        projectPoints(input, Mat::zeros(3, 1, CV_64FC1), Mat::zeros(3, 1, CV_64FC1),
        intrinsics, distCoeffs, projectedPoints);
        return projectedPoints[0];
    }

    void comb(int N, int K, std::vector<std::vector<int>> &groups)
    {
        int upper_factorial = 1;
        int lower_factorial = 1;
        for (int i = 0; i < K; i++)
        {
            upper_factorial *= (N - i);
            lower_factorial *= (K - i);
        }
        int n_permutations = upper_factorial / lower_factorial;

        std::string bitmask(K, 1);  // K leading 1's
        bitmask.resize(N, 0);       // N-K trailing 0's
        do {
            std::vector<int> group;
            for (int i = 0; i < N; ++i)  // [0..N-1] integers
            {
                if (bitmask[i])
                {
                    group.push_back(i);
                }
            }
            groups.push_back(group);
        } while (std::prev_permutation(bitmask.begin(), bitmask.end()));

        assert(groups.size() == n_permutations);
    }

    void detect_qr(cv::Mat &image) 
    {
        image.copyTo(imageCopy_);
        std::vector<std::vector<cv::Point3f>> boardCorners;
        std::vector<cv::Point3f> boardCircleCenters;
        float width = delta_width_qr_center_;
        float height = delta_height_qr_center_;
        float circle_width = delta_width_circles_ / 2.;
        float circle_height = delta_height_circles_ / 2.;
        boardCorners.resize(4);
        for (int i = 0; i < 4; ++i)
        {
            int x_qr_center = (i % 3) == 0 ? -1 : 1;
            int y_qr_center = (i < 2) ? 1 : -1;
            float x_center = x_qr_center * width;
            float y_center = y_qr_center * height;
            cv::Point3f circleCenter3d(x_qr_center * circle_width,
                                    y_qr_center * circle_height, 0);
            boardCircleCenters.push_back(circleCenter3d);
            for (int j = 0; j < 4; ++j)
            {
                int x_qr = (j % 3) == 0 ? -1 : 1;
                int y_qr = (j < 2) ? 1 : -1;
                cv::Point3f pt3d(x_center + x_qr * marker_size_ / 2.,
                                y_center + y_qr * marker_size_ / 2., 0);
                boardCorners[i].push_back(pt3d);
            }
        }

        std::vector<int> boardIds{1, 2, 4, 3};
        cv::Ptr<cv::aruco::Board> board = cv::aruco::Board::create(boardCorners, dictionary_, boardIds);
        cv::Ptr<cv::aruco::DetectorParameters> parameters = cv::aruco::DetectorParameters::create();

        #if (CV_MAJOR_VERSION == 3 && CV_MINOR_VERSION <= 2) || CV_MAJOR_VERSION < 3
            parameters->doCornerRefinement = true;
        #else
            parameters->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
        #endif

        // Detect markers
        std::vector<int> ids;
        std::vector<std::vector<cv::Point2f>> corners;
        cv::aruco::detectMarkers(image, dictionary_, corners, ids, parameters);
        if (ids.size() > 0) cv::aruco::drawDetectedMarkers(imageCopy_, corners, ids);
        cv::Vec3d rvec(0, 0, 0), tvec(0, 0, 0);
        if (ids.size() >= min_detected_markers_ && ids.size() <= 4) 
        {
            vector<Vec3d> rvecs, tvecs;
            Vec3f rvec_sin, rvec_cos;
            cv::aruco::estimatePoseSingleMarkers(corners, marker_size_, cameraMatrix_, distCoeffs_, rvecs, tvecs);
            for (int i = 0; i < ids.size(); i++)
            {
                double x = tvecs[i][0];
                double y = tvecs[i][1];
                double z = tvecs[i][2];
                cv::drawFrameAxes(imageCopy_, cameraMatrix_, distCoeffs_, rvecs[i], tvecs[i], 0.1);
                tvec[0] += tvecs[i][0];
                tvec[1] += tvecs[i][1];
                tvec[2] += tvecs[i][2];
                rvec_sin[0] += sin(rvecs[i][0]);
                rvec_sin[1] += sin(rvecs[i][1]);
                rvec_sin[2] += sin(rvecs[i][2]);
                rvec_cos[0] += cos(rvecs[i][0]);
                rvec_cos[1] += cos(rvecs[i][1]);
                rvec_cos[2] += cos(rvecs[i][2]);
            }
            tvec = tvec / int(ids.size());
            rvec_sin = rvec_sin / int(ids.size());
            rvec_cos = rvec_cos / int(ids.size());
            rvec[0] = atan2(rvec_sin[0], rvec_cos[0]);
            rvec[1] = atan2(rvec_sin[1], rvec_cos[1]);
            rvec[2] = atan2(rvec_sin[2], rvec_cos[2]);
            pcl::PointCloud<pcl::PointXYZ>::Ptr candidates_cloud(new pcl::PointCloud<pcl::PointXYZ>);
            #if (CV_MAJOR_VERSION == 3 && CV_MINOR_VERSION <= 2) || CV_MAJOR_VERSION < 3
                int valid = cv::aruco::estimatePoseBoard(corners, ids, board, cameraMatrix_, distCoeffs_, rvec, tvec);
            #else
                int valid = cv::aruco::estimatePoseBoard(corners, ids, board, cameraMatrix_, distCoeffs_, rvec, tvec, true);
            #endif

            cv::drawFrameAxes(imageCopy_, cameraMatrix_, distCoeffs_, rvec, tvec, 0.2);
            cv::Mat R(3, 3, cv::DataType<float>::type);
            cv::Rodrigues(rvec, R);
            cv::Mat t = cv::Mat::zeros(3, 1, CV_32F);
            t.at<float>(0) = tvec[0];
            t.at<float>(1) = tvec[1];
            t.at<float>(2) = tvec[2];
            cv::Mat board_transform = cv::Mat::eye(3, 4, CV_32F);
            R.copyTo(board_transform.rowRange(0, 3).colRange(0, 3));
            t.copyTo(board_transform.rowRange(0, 3).col(3));
            for (int i = 0; i < boardCircleCenters.size(); ++i)
            {
                cv::Mat mat = cv::Mat::zeros(4, 1, CV_32F);
                mat.at<float>(0, 0) = boardCircleCenters[i].x;
                mat.at<float>(1, 0) = boardCircleCenters[i].y;
                mat.at<float>(2, 0) = boardCircleCenters[i].z;
                mat.at<float>(3, 0) = 1.0;
                cv::Mat mat_qr = board_transform * mat;
                cv::Point3f center3d;
                center3d.x = mat_qr.at<float>(0, 0);
                center3d.y = mat_qr.at<float>(1, 0);
                center3d.z = mat_qr.at<float>(2, 0);
                cv::Point2f uv;
                uv = projectPointDist(center3d, cameraMatrix_, distCoeffs_);
                circle(imageCopy_, uv, 5, Scalar(0, 255, 0), -1);
                pcl::PointXYZ qr_center;
                qr_center.x = center3d.x;
                qr_center.y = center3d.y;
                qr_center.z = center3d.z;
                candidates_cloud->push_back(qr_center);
            }
            std::vector<std::vector<int>> groups;
            comb(candidates_cloud->size(), 4, groups);
            double groups_scores[groups.size()];  // -1: invalid; 0-1 normalized score
            for (int i = 0; i < groups.size(); ++i) 
            {
                std::vector<pcl::PointXYZ> candidates;
                for (int j = 0; j < groups[i].size(); ++j)
                {
                    pcl::PointXYZ center;
                    center.x = candidates_cloud->at(groups[i][j]).x;
                    center.y = candidates_cloud->at(groups[i][j]).y;
                    center.z = candidates_cloud->at(groups[i][j]).z;
                    candidates.push_back(center);
                }
                Square square_candidate(candidates, delta_width_circles_, delta_height_circles_);
                groups_scores[i] = square_candidate.is_valid() ? 1.0 : -1;
            }
            int best_candidate_idx = -1;
            double best_candidate_score = -1;
            for (int i = 0; i < groups.size(); ++i) 
            {
                if (best_candidate_score == 1 && groups_scores[i] == 1)
                {
                    std::cerr << "[Mono] More than one set of candidates fit target's geometry. "
                        << "Please, make sure your parameters are well set. Exiting callback" << std::endl;
                    return;
                }
                if (groups_scores[i] > best_candidate_score)
                {
                    best_candidate_score = groups_scores[i];
                    best_candidate_idx = i;
                }
            }
            if (best_candidate_idx == -1) 
            {
                std::cerr << "[Mono] Unable to find a candidate set that matches target's geometry" << std::endl;
                return;
            }

            for (int j = 0; j < groups[best_candidate_idx].size(); ++j) 
            {
                centers_cloud->push_back(candidates_cloud->at(groups[best_candidate_idx][j]));
            }

            if (DEBUG) 
            { 
                for (int i = 0; i < centers_cloud->size(); i++)
                {
                    cv::Point3f pt_circle1(centers_cloud->at(i).x, centers_cloud->at(i).y,centers_cloud->at(i).z);
                    cv::Point2f uv_circle1;
                    uv_circle1 = projectPointDist(pt_circle1, cameraMatrix_, distCoeffs_);
                    circle(imageCopy_, uv_circle1, 2, Scalar(255, 0, 255), -1);
                }
            }
        } 
        else 
        {
            std::cerr << ids.size() << " marker(s) found,4 expected. Skipping frame..." << std::endl;
        }
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr  getQRCenterCloud() const { return centers_cloud;}
};


class ROIDetector
{
private:
    const float board_size_length   = 1.4f;
    const float board_size_width    = 1.0f;
    const float board_thickness     = 0.3f;
    const float distance_threshold  = 0.025f;
    double x_min_, x_max_, y_min_, y_max_, z_min_, z_max_;
    double preset_y_min, preset_y_max, intensity_thresh, margin_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr origin_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr filtered_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr identity_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr plane_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  center_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr plane_inliers; //内点buffer
public:
    struct CalibBoardParams
    {
        double circle_radius        = 0.12;  //圆孔半径 [m]
        double delta_width_circles  = 0.50;  //两列圆心横向间距 [m]
        double delta_height_circles = 0.40;  //两行圆心纵向间距 [m]
    };

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr origin_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr filtered_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr identity_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr plane_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr center_pub_;

    ROIDetector(std::shared_ptr<rclcpp::Node> node, double y_min, double y_max, double identity, double margin)
        : origin_cloud_   (new pcl::PointCloud<pcl::PointXYZI>),
          filtered_cloud_ (new pcl::PointCloud<pcl::PointXYZI>),
          identity_cloud_ (new pcl::PointCloud<pcl::PointXYZI>),
          plane_cloud_    (new pcl::PointCloud<pcl::PointXYZI>),
          center_cloud_   (new pcl::PointCloud<pcl::PointXYZ>),
          plane_inliers   (new pcl::PointCloud<pcl::PointXYZI>)
    {
        preset_y_min        = y_min;
        preset_y_max        = y_max;
        intensity_thresh    = identity;
        margin_             = margin;
        origin_pub_         = node->create_publisher<sensor_msgs::msg::PointCloud2>("origin_cloud",   1);
        filtered_pub_       = node->create_publisher<sensor_msgs::msg::PointCloud2>("range_cloud",    1);
        identity_pub_       = node->create_publisher<sensor_msgs::msg::PointCloud2>("identity_cloud", 1);
        plane_pub_          = node->create_publisher<sensor_msgs::msg::PointCloud2>("plane_cloud",    1);
        center_pub_         = node->create_publisher<sensor_msgs::msg::PointCloud2>("center_cloud",   1);
    }

    bool estimateCentersFromPlane(const CalibBoardParams& board, int x_sign)  // +1: X大=左，-1: X大=右
    {
        if (plane_inliers->size() < 200)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetector"), "plane_cloud too small: %zu", plane_inliers->size());
            return false;
        }

        //去除离群点
        // pcl::PointCloud<pcl::PointXYZI>::Ptr clean(new pcl::PointCloud<pcl::PointXYZI>);
        // pcl::StatisticalOutlierRemoval<pcl::PointXYZI> sor;
        // sor.setInputCloud(plane_cloud_);
        // sor.setMeanK(20);
        // sor.setStddevMulThresh(2.0);
        // sor.filter(*clean);

        //粗质心 + 粗PCA
        // Eigen::Vector4f centroid4_rough;
        // pcl::compute3DCentroid(*plane_inliers, centroid4_rough);
        // Eigen::Vector3f centroid_rough(centroid4_rough.x(), centroid4_rough.y(), centroid4_rough.z());

        // Eigen::Matrix3f cov_rough = Eigen::Matrix3f::Zero();
        // for (const auto& p : *plane_inliers)
        // {
        //     Eigen::Vector3f d(p.x-centroid_rough.x(), p.y-centroid_rough.y(), p.z-centroid_rough.z());
        //     cov_rough += d * d.transpose();
        // }
        // Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eig_rough(cov_rough);
        // Eigen::Vector3f bl = eig_rough.eigenvectors().col(2);
        // Eigen::Vector3f bs = eig_rough.eigenvectors().col(1);
        // if (std::fabs(bl.z()) > std::fabs(bs.z())) std::swap(bl, bs);
        // if (bs.z() < 0) bs = -bs;

        // //投影到主轴
        // std::vector<float> proj_long, proj_short;
        // for (const auto& p : *plane_inliers)
        // {
        //     Eigen::Vector3f d(p.x-centroid_rough.x(), p.y-centroid_rough.y(), p.z-centroid_rough.z());
        //     proj_long.push_back(d.dot(bl));
        //     proj_short.push_back(d.dot(bs));
        // }

        // //分位数中点修正质心
        // auto percentile = [](std::vector<float>& v, float p) -> float {
        //     std::sort(v.begin(), v.end());
        //     int idx = std::clamp(int(p * float(v.size())), 0, int(v.size())-1);
        //     return v[idx];
        // };
        // //去极值
        // float long_lo       = percentile(proj_long,  0.10f);
        // float long_hi       = percentile(proj_long,  0.90f);
        // float short_lo      = percentile(proj_short, 0.10f);
        // float short_hi      = percentile(proj_short, 0.90f);
        // float offset_long   = (long_lo  + long_hi)  / 2.0f;
        // float offset_short  = (short_lo + short_hi) / 2.0f;

        // Eigen::Vector3f centroid = centroid_rough + offset_long  * bl + offset_short * bs;

        // RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),
        //     "Centroid correction: long_offset=%.4f short_offset=%.4f", offset_long, offset_short);
        // RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),
        //     "Refined range: long=[%.3f, %.3f] short=[%.3f, %.3f]", long_lo, long_hi, short_lo, short_hi);

        // //裁剪一次
        // float half_width  = 0.73f;
        // float half_height = 0.53f;
        // pcl::PointCloud<pcl::PointXYZI>::Ptr plane_trimmed(new pcl::PointCloud<pcl::PointXYZI>);
        // for (const auto& p : *plane_inliers)
        // {
        //     Eigen::Vector3f d(p.x - centroid_rough.x(), p.y - centroid_rough.y(), p.z - centroid_rough.z());
        //     if (std::fabs(d.dot(bl)) < half_width && std::fabs(d.dot(bs)) < half_height)
        //         plane_trimmed->push_back(p);
        // }
        // RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Plane trimmed: %zu -> %zu", plane_trimmed->size(), plane_trimmed->size());
        
        // //重新计算质心
        Eigen::Vector4f centroid4_refined;
        pcl::compute3DCentroid(*plane_inliers, centroid4_refined);
        Eigen::Vector3f centroid(centroid4_refined.x(), centroid4_refined.y(), centroid4_refined.z());

        //二轮精确PCA
        Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
        //for (const auto& p : *clean)
        for(const auto& p : *plane_inliers)
        {
            Eigen::Vector3f d(p.x-centroid.x(), p.y-centroid.y(), p.z-centroid.z());
            cov += d * d.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eig(cov);
        Eigen::Vector3f normal    = eig.eigenvectors().col(0);
        Eigen::Vector3f board_long  = eig.eigenvectors().col(2);
        Eigen::Vector3f board_short = eig.eigenvectors().col(1);

        //修正轴方向符号,法向量朝向雷达原点
        if (normal.dot(-centroid) < 0) normal = -normal;
        //横轴朝向：x_sign决定
        // x_sign>0: X大=右，board_long的X分量应为正（朝右）
        // x_sign<0: X大=左，board_long的X分量应为负（朝左）
        x_sign = -1 * x_sign;
        if (x_sign > 0 && board_long.x() < 0) board_long = -board_long;
        if (x_sign < 0 && board_long.x() > 0) board_long = -board_long;
        //纵轴朝上：Z大=上方
        if (board_short.z() < 0) board_short = -board_short;
        //验证推算出的板尺寸
        float half_w = 0.0f, half_h = 0.0f;
        //for (const auto& p : *clean)
        for(const auto& p : *plane_inliers)
        {
            Eigen::Vector3f d(p.x - centroid.x(), p.y - centroid.y(), p.z - centroid.z());
            half_w = std::max(half_w, std::fabs(d.dot(board_long)));
            half_h = std::max(half_h, std::fabs(d.dot(board_short)));
        }

        float expect_half_w = float(board.delta_width_circles  / 2.0 + board.circle_radius);
        float expect_half_h = float(board.delta_height_circles / 2.0 + board.circle_radius);

        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),
            "Board size: w=%.3f (expect~%.3f) h=%.3f (expect~%.3f)",
            half_w*2, expect_half_w*2, half_h*2, expect_half_h*2);

        //尺寸偏差太大说明ROI不干净或PCA方向算错
        const float tol = 0.02f;
        if (std::fabs(half_w*2 - expect_half_w*2) > tol || std::fabs(half_h*2 - expect_half_h*2) > tol)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetector"), "Board size mismatch, check ROI or PCA axes.");
        }

        //用设计参数沿主轴方向硬推4个圆心（直接在3D空间里算）
        float hw = float(board.delta_width_circles)  / 2.0f;
        float hh = float(board.delta_height_circles) / 2.0f;

        //4个圆心相对板中心的3D偏移
        std::vector<Eigen::Vector3f> offsets = {
            -hw * board_long + hh * board_short,  // 左上
            hw * board_long + hh * board_short,  // 右上
            -hw * board_long - hh * board_short,  // 左下
            hw * board_long - hh * board_short,  // 右下
        };

        center_cloud_->clear();
        const char* label[] = {"左上","右上","左下","右下"};
        for (size_t i = 0; i < offsets.size(); ++i)
        {
            Eigen::Vector3f c = centroid + offsets[i];
            center_cloud_->push_back(pcl::PointXYZ(c.x(), c.y(), c.z()));
            RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "[%s]:(%.4f, %.4f, %.4f)", label[i], c.x(), c.y(), c.z());
        }
        *plane_cloud_ = *plane_inliers;
        return true;
    }

    bool autoDetectROI(pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud)
    {
        //默认范围直通滤波
        pcl::PassThrough<pcl::PointXYZI> pass;
        pass.setInputCloud(cloud);
        pass.setFilterFieldName("x"); pass.setFilterLimits(-6.5, 6.5);
        pass.filter(*filtered_cloud_);
        pass.setInputCloud(filtered_cloud_);
        pass.setFilterFieldName("y"); pass.setFilterLimits(preset_y_min, preset_y_max);//X、Z范围基本固定，Y轴用传递参数配置粗略范围
        pass.filter(*filtered_cloud_);
        pass.setInputCloud(filtered_cloud_);
        pass.setFilterFieldName("z"); pass.setFilterLimits(-1.5, 1.5);
        pass.filter(*filtered_cloud_);
        RCLCPP_INFO(rclcpp::get_logger("AutoROI"), "range filtered: %ld points", filtered_cloud_->size());

        //反射强度过滤底噪
        pcl::ConditionalRemoval<pcl::PointXYZI> cr;
        pcl::ConditionAnd<pcl::PointXYZI>::Ptr cond(new pcl::ConditionAnd<pcl::PointXYZI>);
        cond->addComparison(pcl::FieldComparison<pcl::PointXYZI>::ConstPtr(
            new pcl::FieldComparison<pcl::PointXYZI>("intensity", pcl::ComparisonOps::GT, intensity_thresh)));
        cr.setCondition(cond);
        cr.setInputCloud(filtered_cloud_);
        cr.setKeepOrganized(false);
        cr.filter(*identity_cloud_);
        RCLCPP_INFO(rclcpp::get_logger("AutoROI"), "intensity filtered points: %zu", identity_cloud_->size());

        if (identity_cloud_->empty()) return false;

        //聚类
        pcl::search::KdTree<pcl::PointXYZI>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZI>);
        tree->setInputCloud(identity_cloud_);
        std::vector<pcl::PointIndices> clusters;
        pcl::EuclideanClusterExtraction<pcl::PointXYZI> ec;
        ec.setClusterTolerance(0.05);
        ec.setMinClusterSize(1);
        ec.setMaxClusterSize(100000);
        ec.setSearchMethod(tree);
        ec.setInputCloud(identity_cloud_);
        ec.extract(clusters);

        if (clusters.empty()) return false;
        //取最大的簇认为是标定板簇
        auto target_cluster_it = std::max_element(
            clusters.begin(), 
            clusters.end(),
            [](const pcl::PointIndices& a, const pcl::PointIndices& b) {
                return a.indices.size() < b.indices.size();
            }
        );
        const pcl::PointIndices& target_cluster_indices = *target_cluster_it;
        pcl::PointCloud<pcl::PointXYZI>::Ptr plane(new pcl::PointCloud<pcl::PointXYZI>);
        for (const auto& idx : target_cluster_indices.indices)
            plane->push_back(identity_cloud_->points[idx]);

        //RANSAC解平面方程，确定法向量，去除和平面距离超过阈值的杂点，推算圆心关键点
        pcl::ModelCoefficients::Ptr coeff(new pcl::ModelCoefficients);
        pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
        pcl::SACSegmentation<pcl::PointXYZI> seg;
        seg.setModelType(pcl::SACMODEL_PLANE);
        seg.setMethodType(pcl::SAC_RANSAC);
        seg.setDistanceThreshold(0.01);
        seg.setInputCloud(plane);
        seg.segment(*inliers, *coeff);
        float plane_ratio = float(inliers->indices.size()) / float(plane->size());
        RCLCPP_INFO(rclcpp::get_logger("AutoROI"), "Cluster size=%zu, plane_ratio=%.2f", plane->size(), plane_ratio);
        //缓存内点复用
        pcl::ExtractIndices<pcl::PointXYZI> ext;
        ext.setInputCloud(plane);
        ext.setIndices(inliers);
        ext.filter(*plane_inliers);

        if (plane_ratio < 0.8f) return false;

        float a=coeff->values[0], b=coeff->values[1];
        float c=coeff->values[2], d=coeff->values[3];
        float norm_len = std::sqrt(a*a + b*b + c*c);
        pcl::PointCloud<pcl::PointXYZI>::Ptr plane_strict(new pcl::PointCloud<pcl::PointXYZI>);
        for (const auto& p : *identity_cloud_)
        {
            float dist = std::fabs(a*p.x + b*p.y + c*p.z + d) / norm_len;
            if (dist < distance_threshold)
                plane_strict->push_back(p);
        }
        *plane_cloud_ = *plane_strict;

        //检查尺寸是否和标定板匹配
        float xmin=1e9, xmax=-1e9;
        float ymin=1e9, ymax=-1e9;
        float zmin=1e9, zmax=-1e9;
        for (const auto& p : *plane_cloud_)
        {
            xmin=std::min(xmin, p.x); xmax=std::max(xmax, p.x);
            ymin=std::min(ymin, p.y); ymax=std::max(ymax, p.y);
            zmin=std::min(zmin, p.z); zmax=std::max(zmax, p.z);
        }

        std::vector<float> dims = {
            xmax-xmin,  //长
            zmax-zmin,  //宽
            ymax-ymin,  //厚
        };

        RCLCPP_INFO(rclcpp::get_logger("AutoROI"), "Dims: %.3f %.3f %.3f",dims[0], dims[1], dims[2]);

        x_min_ = xmin - margin_; x_max_ = xmax + margin_;
        y_min_ = ymin - margin_; y_max_ = ymax + margin_;
        z_min_ = zmin - margin_; z_max_ = zmax + margin_;

        RCLCPP_INFO(rclcpp::get_logger("AutoROI"),
            "Auto ROI: X[%.3f, %.3f] Y[%.3f, %.3f] Z[%.3f, %.3f]",
            x_min_, x_max_, y_min_, y_max_, z_min_, z_max_);

        return true;
    }


    pcl::PointCloud<pcl::PointXYZI>::Ptr getOriginCloud()    const { return origin_cloud_;  }
    pcl::PointCloud<pcl::PointXYZI>::Ptr getFilteredCloud()  const { return filtered_cloud_;}
    pcl::PointCloud<pcl::PointXYZI>::Ptr getIdentityCloud()  const { return identity_cloud_;}
    pcl::PointCloud<pcl::PointXYZI>::Ptr getPlaneCloud()     const { return plane_cloud_;   }
    pcl::PointCloud<pcl::PointXYZ>::Ptr  getCenterCloud()    const { return center_cloud_;  }
};



int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("roi_test");

    // QRDetector qrDetector(node);
    // ROIDetector roiDetector(node, 2.5, 7.5, 40.0, 0.01);

    // pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>);
    // if (pcl::io::loadPCDFile<pcl::PointXYZI>("/home/agi/xyz_workspace/src/fast_calib_multi/data/03l/6_5m_mid.pcd", *cloud) == -1)
    // {
    //     PCL_ERROR("无法读取 PCD 文件\n");
    //     return -1;
    // }
    // cv::Mat image = cv::imread("/home/agi/xyz_workspace/src/fast_calib_multi/data/03l/6_5m_mid.png", cv::IMREAD_UNCHANGED);
    // if (4 == image.channels())
    //     cv::cvtColor(image, image, cv::COLOR_BGRA2BGR);
    // if (image.empty())
    // {
    //     std::cerr << "[Error]read image failed:" << std::endl;
    //     return -1;
    // }

    // roiDetector.autoDetectROI(cloud);
    // ROIDetector::CalibBoardParams params;
    // roiDetector.estimateCentersFromPlane(params, 1);
    // qrDetector.detect_qr(image);
    // pcl::PointCloud<pcl::PointXYZI>::Ptr original_cloud     = roiDetector.getOriginCloud();
    // pcl::PointCloud<pcl::PointXYZI>::Ptr range_cloud        = roiDetector.getFilteredCloud();
    // pcl::PointCloud<pcl::PointXYZI>::Ptr identity_cloud     = roiDetector.getIdentityCloud();
    // pcl::PointCloud<pcl::PointXYZI>::Ptr plane_cloud        = roiDetector.getPlaneCloud();
    // pcl::PointCloud<pcl::PointXYZ>::Ptr  lidar_center_cloud = roiDetector.getCenterCloud();
    // pcl::PointCloud<pcl::PointXYZ>::Ptr  image_center_cloud = qrDetector.getQRCenterCloud();

    // pcl::PointCloud<pcl::PointXYZ>::Ptr lidar_centers (new pcl::PointCloud<pcl::PointXYZ>);
    // pcl::PointCloud<pcl::PointXYZ>::Ptr image_centers (new pcl::PointCloud<pcl::PointXYZ>);

    // Eigen::Vector3f world_up_lidar(0, 0, 1);
    // sortCenters(lidar_center_cloud, lidar_centers, world_up_lidar, 1);
    // Eigen::Vector3f world_up_camera(0, -1, 0);
    // sortCenters(image_center_cloud, image_centers, world_up_camera);
    // Eigen::Matrix4f transformation;
    // pcl::registration::TransformationEstimationSVD<pcl::PointXYZ, pcl::PointXYZ> svd;
    // svd.estimateRigidTransformation(*lidar_centers, *image_centers, transformation);
    // RCLCPP_INFO(rclcpp::get_logger("Calibration"), "T_cam_lidar:");
    // RCLCPP_INFO(rclcpp::get_logger("Calibration"), "    %f %f %f %f", transformation(0,0), transformation(0,1), transformation(0,2), transformation(0,3));
    // RCLCPP_INFO(rclcpp::get_logger("Calibration"), "    %f %f %f %f", transformation(1,0), transformation(1,1), transformation(1,2), transformation(1,3));
    // RCLCPP_INFO(rclcpp::get_logger("Calibration"), "    %f %f %f %f", transformation(2,0), transformation(2,1), transformation(2,2), transformation(2,3));
    // RCLCPP_INFO(rclcpp::get_logger("Calibration"), "    %f %f %f %f", transformation(3,0), transformation(3,1), transformation(3,2), transformation(3,3));

    // //误差计算
    // pcl::PointCloud<pcl::PointXYZ>::Ptr aligned_sample(new pcl::PointCloud<pcl::PointXYZ>);
    // alignPointCloud(lidar_centers, aligned_sample, transformation);
    // double dist_rmse = computeRMSE(image_centers, aligned_sample);
    // RCLCPP_INFO(rclcpp::get_logger("Calibration"), "3D RMSE: %f", dist_rmse);
    // float pixel_rmse = computeReprojRMSE(lidar_centers, image_centers, transformation, qrDetector.cameraMatrix_, qrDetector.distCoeffs_, false);
    // RCLCPP_INFO(rclcpp::get_logger("Calibration"), "reprojection pixel RMSE: %f", pixel_rmse);
    // //点云上色
    // pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored(new pcl::PointCloud<pcl::PointXYZRGB>);
    // projectPointCloudToImage(cloud, transformation, qrDetector.cameraMatrix_, qrDetector.distCoeffs_, image, colored);
    // pcl::io::savePCDFileASCII("/home/agi/xyz_workspace/src/fast_calib_multi/output/colored_test.pcd", *colored);
    // cv::imwrite("/home/agi/xyz_workspace/src/fast_calib_multi/output/qr_detect_test.png", qrDetector.imageCopy_);

    // std::ofstream f("/home/agi/xyz_workspace/src/fast_calib_multi/output/calib_result_test.txt");
    // if (f.is_open())
    // {
    //     f << "# FAST-LIVO2 calibration format\n";
    //     f << "cam_model: Pinhole\ncam_width: " << 1920
    //     << "\ncam_height: " << 1080 << "\nscale: 1.0\n";
    //     f << "cam_fx: " << 1071.73 << "\ncam_fy: " << 1076.8 << "\n";
    //     f << "cam_cx: " << 956.235 << "\ncam_cy: " << 515.653 << "\n";
    //     f << "cam_d0: " << -0.320786 << "\ncam_d1: " << 0.074923 << "\n";
    //     f << "cam_d2: " <<  0.001235 << "\ncam_d3: " << 0.000774 << "\n";
    //     f << "\nRcl: [" << std::fixed << std::setprecision(6);
    //     for (int r=0;r < 3;r++)
    //     {
    //         f << (r==0?"":" ") << std::setw(10) << transformation(r,0) << ", "
    //             << std::setw(10) << transformation(r,1) << ", "
    //             << std::setw(10) << transformation(r,2) << (r<2?",\n":"]\n");
    //     }
    //     f << "\nPcl: [" << std::setw(10) << transformation(0,3) << ", "
    //     << std::setw(10) << transformation(1,3) << ", " << std::setw(10) << transformation(2,3) << "]\n";
    //     f.close();
    //     RCLCPP_INFO(rclcpp::get_logger("SaveCalibrationResults"), "Calibration result saved: %s", "/home/agi/xyz_workspace/src/fast_calib_multi/output/calib_result_test.txt");
    // }

    // std_msgs::msg::Header hdr;
    // hdr.stamp    = node->now();
    // hdr.frame_id = "map";

    // auto make_msg = [&hdr](auto cloud_ptr)
    // {
    //     sensor_msgs::msg::PointCloud2 msg;
    //     pcl::toROSMsg(*cloud_ptr, msg);
    //     msg.header = hdr;
    //     return msg;
    // };
    // auto origin_msg     = make_msg(original_cloud);
    // auto filtered_msg   = make_msg(range_cloud);
    // auto identity_msg   = make_msg(identity_cloud);
    // auto plane_msg      = make_msg(plane_cloud);
    // auto center_msg     = make_msg(lidar_center_cloud);
    // rclcpp::Rate rate(1);
    // while (rclcpp::ok())
    // {
    //     roiDetector.origin_pub_->publish(origin_msg);
    //     roiDetector.filtered_pub_->publish(filtered_msg);
    //     roiDetector.identity_pub_->publish(identity_msg);
    //     roiDetector.plane_pub_->publish(plane_msg);
    //     roiDetector.center_pub_->publish(center_msg);
    //     rclcpp::spin_some(node);
    //     rate.sleep();
    // }
 
    // rclcpp::shutdown();
    return 0;
}