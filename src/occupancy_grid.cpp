#include <cmath>
#include <queue>
#include <numeric>
#include <iostream>
#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>
#include <opencv2/aruco.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/common/centroid.h>
#include <pcl/common/transforms.h>
#include <pcl/features/boundary.h>
#include <pcl/features/normal_3d.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/passthrough.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/conditional_removal.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/registration/transformation_estimation_svd.h>

#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>


#include "common_lib.h"

/*
测试程序，用于单样本实验
 * 
*/

class QRDetect 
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

    QRDetect(std::shared_ptr<rclcpp::Node> node) : centers_cloud(new pcl::PointCloud<pcl::PointXYZ>)
    {
        marker_size_            = 0.16;
        delta_width_qr_center_  = 0.55;
        delta_height_qr_center_ = 0.35;
        delta_width_circles_    = 0.50;
        delta_height_circles_   = 0.40;
        min_detected_markers_   = 4;
        // Initialize camera matrix
        cameraMatrix_ = (cv::Mat_<float>(3, 3) << 1043.03, 0,       940.218,
                                                  0,       1044.01, 503.313,
                                                  0,       0,       1);                           
        // Initialize distortion coefficients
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

        if (DEBUG)
            cout << N << " centers found. Iterating over " << n_permutations
                << " possible sets of candidates" << endl;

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
        // Create vector of markers corners. 4 markers * 4 corners
        // Markers order:
        // 0-------1
        // |       |
        // |   C   |
        // |       |
        // 3-------2
        // WARNING: IDs are in different order:
        // Marker 0 -> aRuCo ID: 1
        // Marker 1 -> aRuCo ID: 2
        // Marker 2 -> aRuCo ID: 4
        // Marker 3 -> aRuCo ID: 3
        std::vector<std::vector<cv::Point3f>> boardCorners;
        std::vector<cv::Point3f> boardCircleCenters;
        float width = delta_width_qr_center_;
        float height = delta_height_qr_center_;
        float circle_width = delta_width_circles_ / 2.;
        float circle_height = delta_height_circles_ / 2.;
        boardCorners.resize(4);
        for (int i = 0; i < 4; ++i)
        {
            int x_qr_center =
                (i % 3) == 0 ? -1 : 1;  // x distances are substracted for QRs on the
                                        // left, added otherwise
            int y_qr_center =
                (i < 2) ? 1 : -1;  // y distances are added for QRs above target's
                                // center, substracted otherwise
            float x_center = x_qr_center * width;
            float y_center = y_qr_center * height;

            cv::Point3f circleCenter3d(x_qr_center * circle_width,
                                    y_qr_center * circle_height, 0);
            boardCircleCenters.push_back(circleCenter3d);
            for (int j = 0; j < 4; ++j)
            {
                int x_qr = (j % 3) == 0 ? -1 : 1;  // x distances are added for QRs 0 and
                                                    // 3, substracted otherwise
                int y_qr = (j < 2) ? 1 : -1;  // y distances are added for QRs 0 and 1,
                                                // substracted otherwise
                cv::Point3f pt3d(x_center + x_qr * marker_size_ / 2.,
                                y_center + y_qr * marker_size_ / 2., 0);
                boardCorners[i].push_back(pt3d);
            }
        }

        std::vector<int> boardIds{1, 2, 4, 3};  // IDs order as explained above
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

        // Draw detections if at least one marker detected
        if (ids.size() > 0) cv::aruco::drawDetectedMarkers(imageCopy_, corners, ids);

        cv::Vec3d rvec(0, 0, 0), tvec(0, 0, 0);  // Vectors to store initial guess

        // ids.size(): 4
        // Compute initial guess as average of individual markers poses
        if (ids.size() >= min_detected_markers_ && ids.size() <= TARGET_NUM_CIRCLES) 
        {
            // Estimate 3D position of the markers
            vector<Vec3d> rvecs, tvecs;
            Vec3f rvec_sin, rvec_cos;
            cv::aruco::estimatePoseSingleMarkers(corners, marker_size_, cameraMatrix_, distCoeffs_, rvecs, tvecs);
            // Draw markers' axis and centers in color image (Debug purposes)
            for (int i = 0; i < ids.size(); i++)
            {
                double x = tvecs[i][0];
                double y = tvecs[i][1];
                double z = tvecs[i][2];
                cv::drawFrameAxes(imageCopy_, cameraMatrix_, distCoeffs_, rvecs[i], tvecs[i], 0.1);
                // Accumulate pose for initial guess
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
            // Compute average pose. Rotation computed as atan2(sin/cos)
            tvec = tvec / int(ids.size());
            rvec_sin = rvec_sin / int(ids.size());  // Average sin
            rvec_cos = rvec_cos / int(ids.size());  // Average cos
            rvec[0] = atan2(rvec_sin[0], rvec_cos[0]);
            rvec[1] = atan2(rvec_sin[1], rvec_cos[1]);
            rvec[2] = atan2(rvec_sin[2], rvec_cos[2]);
            // pcl::PointCloud<pcl::PointXYZ>::Ptr centers_cloud(new pcl::PointCloud<pcl::PointXYZ>);
            pcl::PointCloud<pcl::PointXYZ>::Ptr candidates_cloud(new pcl::PointCloud<pcl::PointXYZ>);

            // Estimate 3D position of the board using detected markers
            #if (CV_MAJOR_VERSION == 3 && CV_MINOR_VERSION <= 2) || CV_MAJOR_VERSION < 3
                int valid = cv::aruco::estimatePoseBoard(corners, ids, board, cameraMatrix_, distCoeffs_, rvec, tvec);
            #else
                int valid = cv::aruco::estimatePoseBoard(corners, ids, board, cameraMatrix_, distCoeffs_, rvec, tvec, true);
            #endif

            cv::drawFrameAxes(imageCopy_, cameraMatrix_, distCoeffs_, rvec, tvec, 0.2);
            // Build transformation matrix to calibration target axis
            cv::Mat R(3, 3, cv::DataType<float>::type);
            cv::Rodrigues(rvec, R);
            cv::Mat t = cv::Mat::zeros(3, 1, CV_32F);
            t.at<float>(0) = tvec[0];
            t.at<float>(1) = tvec[1];
            t.at<float>(2) = tvec[2];

            cv::Mat board_transform = cv::Mat::eye(3, 4, CV_32F);
            R.copyTo(board_transform.rowRange(0, 3).colRange(0, 3));
            t.copyTo(board_transform.rowRange(0, 3).col(3));

            // Compute coordintates of circle centers
            for (int i = 0; i < boardCircleCenters.size(); ++i)
            {
                cv::Mat mat = cv::Mat::zeros(4, 1, CV_32F);
                mat.at<float>(0, 0) = boardCircleCenters[i].x;
                mat.at<float>(1, 0) = boardCircleCenters[i].y;
                mat.at<float>(2, 0) = boardCircleCenters[i].z;
                mat.at<float>(3, 0) = 1.0;

                // Transform center to target coords
                cv::Mat mat_qr = board_transform * mat;
                cv::Point3f center3d;
                center3d.x = mat_qr.at<float>(0, 0);
                center3d.y = mat_qr.at<float>(1, 0);
                center3d.z = mat_qr.at<float>(2, 0);

                // Draw center (DEBUG)
                cv::Point2f uv;
                uv = projectPointDist(center3d, cameraMatrix_, distCoeffs_);
                circle(imageCopy_, uv, 5, Scalar(0, 255, 0), -1);

                // Add center to list
                pcl::PointXYZ qr_center;
                qr_center.x = center3d.x;
                qr_center.y = center3d.y;
                qr_center.z = center3d.z;
                candidates_cloud->push_back(qr_center);
            }
            
            std::vector<std::vector<int>> groups;
            comb(candidates_cloud->size(), TARGET_NUM_CIRCLES, groups);
            double groups_scores[groups.size()];  // -1: invalid; 0-1 normalized score
            // groups.size() 1

            for (int i = 0; i < groups.size(); ++i) 
            {
                std::vector<pcl::PointXYZ> candidates;
                // Build candidates set
                for (int j = 0; j < groups[i].size(); ++j)
                {
                    pcl::PointXYZ center;
                    center.x = candidates_cloud->at(groups[i][j]).x;
                    center.y = candidates_cloud->at(groups[i][j]).y;
                    center.z = candidates_cloud->at(groups[i][j]).z;
                    candidates.push_back(center);
                }

                // Compute candidates score
                Square square_candidate(candidates, delta_width_circles_,
                                        delta_height_circles_);
                groups_scores[i] = square_candidate.is_valid()
                                        ? 1.0
                                        : -1;  // -1 when it's not valid, 1 otherwise
            }

            int best_candidate_idx = -1;
            double best_candidate_score = -1;
            for (int i = 0; i < groups.size(); ++i) 
            {
                if (best_candidate_score == 1 && groups_scores[i] == 1)
                {
                    // Exit 4: Several candidates fit target's geometry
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
                // Exit: No candidates fit target's geometry
                std::cerr << "[Mono] Unable to find a candidate set that matches target's geometry" << std::endl;
                return;
            }

            for (int j = 0; j < groups[best_candidate_idx].size(); ++j) 
            {
                centers_cloud->push_back(candidates_cloud->at(groups[best_candidate_idx][j]));
            }

            if (DEBUG) 
            { 
                // Draw centers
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
            // Markers found != TARGET_NUM_CIRCLES
            std::cerr << ids.size() << " marker(s) found, " << TARGET_NUM_CIRCLES << " expected. Skipping frame..." << std::endl;
        }
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr  getQRCenterCloud() const { return centers_cloud;}
};


struct CalibBoardParams
{
    double circle_radius        = 0.12;  // 圆孔半径 [m]
    double delta_width_circles  = 0.50;  // 两列圆心横向间距 [m]
    double delta_height_circles = 0.40;  // 两行圆心纵向间距 [m]
};
 

struct OccupancyGrid2D
{
    float origin_x, origin_y;  // 网格左下角在对齐坐标系下的坐标
    float resolution;          // 每格边长 [m]
    int   cols, rows;          // 网格列数、行数
    std::vector<int> data;     // 每格点数，0 = free
 
    void build(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
               float res, float margin = 0.05f)
    {
        resolution = res;
        //求点云2D范围
        float xmin =  1e9f, xmax = -1e9f;
        float ymin =  1e9f, ymax = -1e9f;
        for (const auto& pt : *cloud)
        {
            xmin = std::min(xmin, pt.x); xmax = std::max(xmax, pt.x);
            ymin = std::min(ymin, pt.y); ymax = std::max(ymax, pt.y);
        }
 
        origin_x = xmin - margin;
        origin_y = ymin - margin;
        cols = int((xmax - xmin + 2.0f * margin) / resolution) + 1;
        rows = int((ymax - ymin + 2.0f * margin) / resolution) + 1;
        data.assign(cols * rows, 0);
 
        // 点云投票
        for (const auto& pt : *cloud)
        {
            int c = int((pt.x - origin_x) / resolution);
            int r = int((pt.y - origin_y) / resolution);
            if (c >= 0 && c < cols && r >= 0 && r < rows)
                data[r * cols + c]++;
        }
    }
 
    //格子坐标 → 世界坐标（格子中心）
    float cellCenterX(int c) const { return origin_x + (c + 0.5f) * resolution; }
    float cellCenterY(int r) const { return origin_y + (r + 0.5f) * resolution; }
    bool  isFree(int r, int c) const { return data[r * cols + c] == 0; }
};
 

std::vector<std::vector<std::pair<int,int>>> findFreeComponents(const OccupancyGrid2D& grid)
{
    const int R = grid.rows, C = grid.cols;
    std::vector<bool> visited(R * C, false);
    std::vector<std::vector<std::pair<int,int>>> components;
 
    const int dr[] = { 0,  0, 1, -1};
    const int dc[] = { 1, -1, 0,  0};
 
    for (int r0 = 0; r0 < R; ++r0)
    for (int c0 = 0; c0 < C; ++c0)
    {
        if (!grid.isFree(r0, c0) || visited[r0 * C + c0]) continue;
 
        std::vector<std::pair<int,int>> comp;
        std::queue<std::pair<int,int>> q;
        q.push({r0, c0});
        visited[r0 * C + c0] = true;
 
        while (!q.empty())
        {
            auto [r, c] = q.front(); q.pop();
            comp.push_back({r, c});
            for (int d = 0; d < 4; ++d)
            {
                int nr = r + dr[d], nc = c + dc[d];
                if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
                if (visited[nr * C + nc] || !grid.isFree(nr, nc)) continue;
                visited[nr * C + nc] = true;
                q.push({nr, nc});
            }
        }
        components.push_back(comp);
    }
    return components;
}
 
 
class LidarDetect
{
private:
    double x_min_, x_max_, y_min_, y_max_, z_min_, z_max_;
    CalibBoardParams board_;
 
    pcl::PointCloud<pcl::PointXYZI>::Ptr filtered_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr plane_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  aligned_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  center_z0_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  center_cloud_;
 
public:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr filtered_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr plane_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr aligned_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr center_z0_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr center_pub_;
 
    LidarDetect(std::shared_ptr<rclcpp::Node> node)
        : filtered_cloud_ (new pcl::PointCloud<pcl::PointXYZI>),
          plane_cloud_    (new pcl::PointCloud<pcl::PointXYZI>),
          aligned_cloud_  (new pcl::PointCloud<pcl::PointXYZ>),
          center_z0_cloud_(new pcl::PointCloud<pcl::PointXYZ>),
          center_cloud_   (new pcl::PointCloud<pcl::PointXYZ>)
    {
        // ---- 2m ROI ----
        // x_min_ = -0.78; x_max_ =  0.63;
        // y_min_ =  2.64; y_max_ =  2.76;
        // z_min_ = -1.08; z_max_ = -0.08;
        // ---- 3.5m ROI ----
        // x_min_ = -0.77; x_max_ =  0.65;
        // y_min_ =  3.27; y_max_ =  3.46;
        // z_min_ = -1.09; z_max_ = -0.09;
        // ---- 4.5m ROI ----
        // x_min_ = -0.83; x_max_ =  0.60;
        // y_min_ =  4.46; y_max_ =  4.59;
        // z_min_ = -1.12; z_max_ = -0.10;
        // ---- 5.5m ROI ----
        // x_min_ = -0.78; x_max_ =  0.65;
        // y_min_ =  5.6; y_max_ =  5.72;
        // z_min_ = -1.15; z_max_ = -0.14;
        // ---- 6.5m ROI ----
        // x_min_ = -0.74; x_max_ =  0.71;
        // y_min_ =  6.33; y_max_ =  6.45;
        // z_min_ = -1.15; z_max_ = -0.16;

        // ---- 标定板参数 ----
        board_.circle_radius        = 0.12;
        board_.delta_width_circles  = 0.50;
        board_.delta_height_circles = 0.40;
 
        filtered_pub_  = node->create_publisher<sensor_msgs::msg::PointCloud2>("filtered_cloud",  1);
        plane_pub_     = node->create_publisher<sensor_msgs::msg::PointCloud2>("plane_cloud",     1);
        aligned_pub_   = node->create_publisher<sensor_msgs::msg::PointCloud2>("aligned_cloud",   1);
        center_z0_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("center_z0_cloud", 1);
        center_pub_    = node->create_publisher<sensor_msgs::msg::PointCloud2>("center_cloud",    1);
    }
 
    // ------------------------------------------------------------------
    void filterWithIntensity(pcl::PointCloud<pcl::PointXYZI>::Ptr& input_pcl)
    {
        pcl::ConditionalRemoval<pcl::PointXYZI> filtered;
        pcl::ConditionAnd<pcl::PointXYZI>::Ptr field(new pcl::ConditionAnd<pcl::PointXYZI>);
        field->addComparison(pcl::FieldComparison<pcl::PointXYZI>::ConstPtr(
            new pcl::FieldComparison<pcl::PointXYZI>("intensity", pcl::ComparisonOps::GT, 1)));
        filtered.setCondition(field);
        filtered.setInputCloud(input_pcl);
        filtered.setKeepOrganized(false);
        filtered.filter(*input_pcl);
    }
 
    // ------------------------------------------------------------------
    void detect_lidar(pcl::PointCloud<pcl::PointXYZI>::Ptr cloud)
    {
        //强度滤波 ----
        filterWithIntensity(cloud);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),
                    "Intensity filtered: %ld points", cloud->size());

        //ROI 直通滤波 ----
        filtered_cloud_->clear();
        pcl::PassThrough<pcl::PointXYZI> pass;
        pass.setInputCloud(cloud);
        pass.setFilterFieldName("x"); pass.setFilterLimits(x_min_, x_max_);
        pass.filter(*filtered_cloud_);
        pass.setInputCloud(filtered_cloud_);
        pass.setFilterFieldName("y"); pass.setFilterLimits(y_min_, y_max_);
        pass.filter(*filtered_cloud_);
        pass.setInputCloud(filtered_cloud_);
        pass.setFilterFieldName("z"); pass.setFilterLimits(z_min_, z_max_);
        pass.filter(*filtered_cloud_);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),
                    "ROI filtered: %ld points", filtered_cloud_->size());
 
        //体素下采样 ----
        pcl::VoxelGrid<pcl::PointXYZI> vg;
        vg.setInputCloud(filtered_cloud_);
        vg.setLeafSize(0.005f, 0.005f, 0.005f);
        vg.filter(*filtered_cloud_);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),
                    "Voxel down-sampled: %ld points", filtered_cloud_->size());
 
        //RANSAC平面分割 ----
        plane_cloud_->clear();
        pcl::ModelCoefficients::Ptr coeff(new pcl::ModelCoefficients);
        pcl::PointIndices::Ptr      inliers(new pcl::PointIndices);
        pcl::SACSegmentation<pcl::PointXYZI> seg;
        seg.setModelType(pcl::SACMODEL_PLANE);
        seg.setMethodType(pcl::SAC_RANSAC);
        seg.setDistanceThreshold(0.01);
        seg.setInputCloud(filtered_cloud_);
        seg.segment(*inliers, *coeff);
        pcl::ExtractIndices<pcl::PointXYZI> ext;
        ext.setInputCloud(filtered_cloud_);
        ext.setIndices(inliers);
        ext.filter(*plane_cloud_);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),
                    "Plane inliers: %ld points", plane_cloud_->size());
 
        //旋转对齐到 Z=0 ----
        aligned_cloud_->clear();
        Eigen::Vector3d normal(coeff->values[0], coeff->values[1], coeff->values[2]);
        normal.normalize();
        if (normal.z() < 0) normal = -normal;  // 保证朝向正Z
 
        Eigen::Vector3d z_axis(0, 0, 1);
        Eigen::Vector3d rot_axis  = normal.cross(z_axis);
        double          rot_angle = std::acos(std::clamp(normal.dot(z_axis), -1.0, 1.0));
        Eigen::Matrix3d R = Eigen::AngleAxisd(rot_angle, rot_axis.normalized())
                                .toRotationMatrix();
        Eigen::Matrix3d R_inv = R.inverse();
 
        float avg_z = 0.0f;
        for (const auto& pt : *plane_cloud_)
        {
            Eigen::Vector3d ap = R * Eigen::Vector3d(pt.x, pt.y, pt.z);
            aligned_cloud_->push_back(pcl::PointXYZ(
                float(ap.x()), float(ap.y()), 0.0f));
            avg_z += float(ap.z());
        }
        avg_z /= float(plane_cloud_->size());
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),
                    "Aligned cloud: %ld points, avg_z=%.4f",
                    aligned_cloud_->size(), avg_z);
 
        //构建Occupancy Grid ----
        //分辨率取 circle_radius/5 ≈ 0.024m，保证圆孔内有足够的 free 格子
        const float grid_res = float(board_.circle_radius) / 5.0f;
        OccupancyGrid2D grid;
        grid.build(aligned_cloud_, grid_res);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),
                    "Grid: %d x %d, resolution=%.4f m",
                    grid.cols, grid.rows, grid_res);
 
        //连通域分析，筛选出4个圆孔空洞 ----
        auto components = findFreeComponents(grid);
 
        //按面积（格子数）降序排列
        std::sort(components.begin(), components.end(),
            [](const auto& a, const auto& b){ return a.size() > b.size(); });
 
        //期望圆孔面积范围（给±40%的容差应对倾斜/点云稀疏）
        const double r    = board_.circle_radius;
        const double res2 = double(grid_res) * double(grid_res);
        const int area_min = int(M_PI * (r * 0.6) * (r * 0.6) / res2);
        const int area_max = int(M_PI * (r * 1.4) * (r * 1.4) / res2);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"), "Expected hole area: [%d, %d] cells", area_min, area_max);
 
        //筛选尺寸合理的连通域，计算几何中心
        std::vector<std::pair<float,float>> hole_centers;
        for (const auto& comp : components)
        {
            int area = int(comp.size());
            if (area < area_min || area > area_max) continue;
 
            double cx = 0.0, cy = 0.0;
            for (const auto& [r_idx, c_idx] : comp)
            {
                cx += grid.cellCenterX(c_idx);
                cy += grid.cellCenterY(r_idx);
            }
            cx /= area;
            cy /= area;
            hole_centers.push_back({float(cx), float(cy)});
 
            RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),
                        "  Hole candidate: area=%d cells, center=(%.4f, %.4f)",
                        area, cx, cy);
 
            if (int(hole_centers.size()) == 4) break;
        }

        //====验证4个圆心的几何关系 ----
        center_z0_cloud_->clear();
        center_cloud_->clear();
 
        if (hole_centers.size() != 4)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetect"),
                        "Expected 4 holes, found %zu. "
                        "Try adjusting grid_res or area thresholds.",
                        hole_centers.size());
            return;
        }
 
        //按行列排序：y 大的在上，同行按 x 升序 → 左上、右上、左下、右下
        std::sort(hole_centers.begin(), hole_centers.end(),
            [](const auto& a, const auto& b)
            {
                // y 差距超过 5cm 认为是不同行
                if (std::fabs(a.second - b.second) > 0.05f)
                    return a.second > b.second;
                return a.first < b.first;
            });
 
        //验证间距是否与已知参数吻合（容差 ±3cm）
        const float tol = 0.03f;
        auto dist2D = [](const std::pair<float,float>& a,
                         const std::pair<float,float>& b)
        {
            float dx = a.first - b.first, dy = a.second - b.second;
            return std::sqrt(dx * dx + dy * dy);
        };
 
        float w_top    = dist2D(hole_centers[0], hole_centers[1]);
        float w_bottom = dist2D(hole_centers[2], hole_centers[3]);
        float h_left   = dist2D(hole_centers[0], hole_centers[2]);
        float h_right  = dist2D(hole_centers[1], hole_centers[3]);
 
        bool geom_ok =
            std::fabs(w_top    - float(board_.delta_width_circles))  < tol &&
            std::fabs(w_bottom - float(board_.delta_width_circles))  < tol &&
            std::fabs(h_left   - float(board_.delta_height_circles)) < tol &&
            std::fabs(h_right  - float(board_.delta_height_circles)) < tol;
 
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),
                    "Geometry check: "
                    "w_top=%.4f w_bot=%.4f h_left=%.4f h_right=%.4f  [%s]",
                    w_top, w_bottom, h_left, h_right,
                    geom_ok ? "PASS" : "FAIL");
 
        if (!geom_ok)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetect"),
                        "Geometry check FAILED. "
                        "Holes may be misidentified or board params incorrect.");
        }
 
        //反变换回原始 3D 坐标系 ----
        const char* label[] = {"左上", "右上", "左下", "右下"};
        for (size_t i = 0; i < hole_centers.size(); ++i)
        {
            float cx = hole_centers[i].first;
            float cy = hole_centers[i].second;
            // Z=0 对齐坐标系下的圆心
            center_z0_cloud_->push_back(pcl::PointXYZ(cx, cy, 0.0f));
            // 恢复 Z 深度后乘 R_inv，变换回雷达坐标系
            Eigen::Vector3d ap(cx, cy, double(avg_z));
            Eigen::Vector3d op = R_inv * ap;
            center_cloud_->push_back(pcl::PointXYZ(float(op.x()), float(op.y()), float(op.z())));
            RCLCPP_INFO(rclcpp::get_logger("LidarDetect"), "  [%s] (%.4f, %.4f, %.4f)", label[i], op.x(), op.y(), op.z());
        }

        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"), "Detection complete: %zu / 4 circle centers", center_cloud_->size());
    }

    pcl::PointCloud<pcl::PointXYZI>::Ptr getFilteredCloud()  const { return filtered_cloud_;  }
    pcl::PointCloud<pcl::PointXYZI>::Ptr getPlaneCloud()     const { return plane_cloud_;     }
    pcl::PointCloud<pcl::PointXYZ>::Ptr  getAlignedCloud()   const { return aligned_cloud_;   }
    pcl::PointCloud<pcl::PointXYZ>::Ptr  getCenterZ0Cloud()  const { return center_z0_cloud_; }
    pcl::PointCloud<pcl::PointXYZ>::Ptr  getCenterCloud()    const { return center_cloud_;    }
};
 
 
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("lidar_detect");
    LidarDetect lidarDetect(node);
    QRDetect qrDetect(node);

    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>);
    if (pcl::io::loadPCDFile<pcl::PointXYZI>("/home/agi/xyz_workspace/src/fast_calib_multi/data/6_5m.pcd", *cloud) == -1)
    {
        PCL_ERROR("无法读取 PCD 文件\n");
        return -1;
    }

    cv::Mat image = cv::imread("/home/agi/xyz_workspace/src/fast_calib_multi/data/6_5m.png", cv::IMREAD_UNCHANGED);
    if (4 == image.channels())
        cv::cvtColor(image, image, cv::COLOR_BGRA2BGR);
    if (image.empty())
    {
        std::cerr << "[Error]read image failed:" << std::endl;
        return -1;
    }

    qrDetect.detect_qr(image);
    lidarDetect.detect_lidar(cloud);

    //对QR和LiDAR检测到的圆心进行排序
    PointCloud<PointXYZ>::Ptr qr_centers(new PointCloud<PointXYZ>);
    PointCloud<PointXYZ>::Ptr lidar_centers(new PointCloud<PointXYZ>);
    //圆心关键点排序
    sortPatternCenters(qrDetect.getQRCenterCloud(), qr_centers, "camera");
    sortPatternCenters(lidarDetect.getCenterCloud(), lidar_centers, "lidar");

    // //手动调整 LiDAR 圆心顺序
    // pcl::PointCloud<pcl::PointXYZ>::Ptr lidar_centers_reordered(new pcl::PointCloud<pcl::PointXYZ>);
    // // 上下颠倒
    // // lidar_centers_reordered->push_back(lidar_centers->points[2]);
    // // lidar_centers_reordered->push_back(lidar_centers->points[3]);
    // // lidar_centers_reordered->push_back(lidar_centers->points[0]);
    // // lidar_centers_reordered->push_back(lidar_centers->points[1]);
    // // 前后颠倒
    // lidar_centers_reordered->push_back(lidar_centers->points[1]);
    // lidar_centers_reordered->push_back(lidar_centers->points[0]);
    // lidar_centers_reordered->push_back(lidar_centers->points[3]);
    // lidar_centers_reordered->push_back(lidar_centers->points[2]);
    // // 上下+前后颠倒
    // // lidar_centers_reordered->push_back(lidar_centers->points[3]); 
    // // lidar_centers_reordered->push_back(lidar_centers->points[2]);
    // // lidar_centers_reordered->push_back(lidar_centers->points[1]);
    // // lidar_centers_reordered->push_back(lidar_centers->points[0]);
    // lidar_centers = lidar_centers_reordered;

    Eigen::Matrix4f transformation;
    pcl::registration::TransformationEstimationSVD<pcl::PointXYZ, pcl::PointXYZ> svd;
    svd.estimateRigidTransformation(*lidar_centers, *qr_centers, transformation);
    pcl::PointCloud<pcl::PointXYZ>::Ptr aligned_lidar_centers(new pcl::PointCloud<pcl::PointXYZ>);
    aligned_lidar_centers->reserve(lidar_centers->size());
    alignPointCloud(lidar_centers, aligned_lidar_centers, transformation);
    double rmse = computeRMSE(qr_centers, aligned_lidar_centers);
    if (rmse > 0) 
    {
        RCLCPP_INFO(rclcpp::get_logger("CalibDemo"), "Distance RMSE: %.2f m", rmse);
    }
    RCLCPP_INFO(rclcpp::get_logger("CalibDemo"), "Distance RMSE: %.2f m", rmse);
    RCLCPP_INFO(rclcpp::get_logger("CalibDemo"), "Extrinsic parameters T_cam_lidar:");
    RCLCPP_INFO(rclcpp::get_logger("CalibDemo"), "    %f %f %f %f", transformation(0,0), transformation(0,1), transformation(0,2), transformation(0,3));
    RCLCPP_INFO(rclcpp::get_logger("CalibDemo"), "    %f %f %f %f", transformation(1,0), transformation(1,1), transformation(1,2), transformation(1,3));
    RCLCPP_INFO(rclcpp::get_logger("CalibDemo"), "    %f %f %f %f", transformation(2,0), transformation(2,1), transformation(2,2), transformation(2,3));
    RCLCPP_INFO(rclcpp::get_logger("CalibDemo"), "    %f %f %f %f", transformation(3,0), transformation(3,1), transformation(3,2), transformation(3,3));

    float pixel_rmse = computeReprojRMSE(
        lidar_centers, qr_centers, transformation,
        qrDetect.cameraMatrix_, qrDetect.distCoeffs_
    );
    RCLCPP_INFO(rclcpp::get_logger("CalibDemo"), "Pixel RMSE: %.2f m", pixel_rmse);

    Params params;
    params.fx = 1043.03; params.fy   = 1044.01;
    params.cx = 940.218; params.cy   = 503.313;
    params.k1 = -0.310556; params.k2 = 0.068079;
    params.p1 = 0.002681; params.p2  = 0.000702;
    params.output_path = "/home/agi/xyz_workspace/src/fast_calib_multi/output";
    //上色可视化
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored_cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
    projectPointCloudToImage(cloud, transformation, qrDetect.cameraMatrix_, qrDetect.distCoeffs_, image, colored_cloud);
    saveCalibrationResults(params, transformation, colored_cloud, qrDetect.imageCopy_, "test");

    std_msgs::msg::Header hdr;
    hdr.stamp    = node->now();
    hdr.frame_id = "map";
 
    auto make_msg = [&hdr](auto cloud_ptr)
    {
        sensor_msgs::msg::PointCloud2 msg;
        pcl::toROSMsg(*cloud_ptr, msg);
        msg.header = hdr;
        return msg;
    };
 
    auto filtered_msg = make_msg(lidarDetect.getFilteredCloud());
    auto plane_msg    = make_msg(lidarDetect.getPlaneCloud());
    auto aligned_msg  = make_msg(lidarDetect.getAlignedCloud());
    auto centerz0_msg = make_msg(lidarDetect.getCenterZ0Cloud());
    auto center_msg   = make_msg(lidarDetect.getCenterCloud());
    auto qr_msg       = make_msg(qrDetect.getQRCenterCloud());

    rclcpp::Rate rate(1);
    while (rclcpp::ok())
    {
        lidarDetect.filtered_pub_ ->publish(filtered_msg);
        lidarDetect.plane_pub_    ->publish(plane_msg);
        lidarDetect.aligned_pub_  ->publish(aligned_msg);
        lidarDetect.center_z0_pub_->publish(centerz0_msg);
        lidarDetect.center_pub_   ->publish(center_msg);
        qrDetect.qr_pub_          ->publish(qr_msg);
        rclcpp::spin_some(node);
        rate.sleep();
    }
 
    rclcpp::shutdown();
    return 0;
}