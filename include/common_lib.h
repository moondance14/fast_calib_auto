#ifndef COMMON_LIB_H
#define COMMON_LIB_H

#include <cmath>
#include <string>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <rclcpp/rclcpp.hpp>
#include <opencv2/opencv.hpp>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/features/boundary.h>
#include <pcl/features/normal_3d.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/registration/transformation_estimation_svd.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/passthrough.h>
#include <sensor_msgs/msg/point_cloud2.hpp>


#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>


using namespace std;
using namespace cv;
using namespace pcl;

#define TARGET_NUM_CIRCLES 4
#define DEBUG 1
#define GEOMETRY_TOLERANCE 0.06


struct SampleResult
{
    int idx;
    pcl::PointCloud<pcl::PointXYZ>::Ptr lidar_centers;
    pcl::PointCloud<pcl::PointXYZ>::Ptr qr_centers;
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud;
    cv::Mat img;
    bool ok;
};

struct SampleParams {
    std::string image_path;
    std::string bag_path;
    std::string lidar_topic;
    std::string image_topic;
    double x_min, x_max;
    double y_min, y_max;
    double z_min, z_max;
};


struct Params {
    double fx, fy, cx, cy;
    double k1, k2, p1, p2;
    double marker_size;
    double delta_width_qr_center, delta_height_qr_center;
    double delta_width_circles,   delta_height_circles;
    double circle_radius;
    int    min_detected_markers;
    std::string output_path;
    std::vector<SampleParams> samples;
};


Params loadParameters(std::shared_ptr<rclcpp::Node> node)
{
    Params params;
    node->declare_parameter("fx", 1215.31801774424);
    node->declare_parameter("fy", 1214.72961288138);
    node->declare_parameter("cx", 1047.86571859677);
    node->declare_parameter("cy", 745.068353101898);
    node->declare_parameter("k1", -0.33574781188503);
    node->declare_parameter("k2",  0.10996870793601);
    node->declare_parameter("p1",  0.000157303079833973);
    node->declare_parameter("p2",  0.000544930726278493);
    node->get_parameter("fx", params.fx); node->get_parameter("fy", params.fy);
    node->get_parameter("cx", params.cx); node->get_parameter("cy", params.cy);
    node->get_parameter("k1", params.k1); node->get_parameter("k2", params.k2);
    node->get_parameter("p1", params.p1); node->get_parameter("p2", params.p2);

    node->declare_parameter("marker_size",             0.16);
    node->declare_parameter("delta_width_qr_center",   0.55);
    node->declare_parameter("delta_height_qr_center",  0.35);
    node->declare_parameter("delta_width_circles",     0.5);
    node->declare_parameter("delta_height_circles",    0.4);
    node->declare_parameter("circle_radius",           0.12);
    node->declare_parameter("min_detected_markers",    3);
    node->get_parameter("marker_size",            params.marker_size);
    node->get_parameter("delta_width_qr_center",  params.delta_width_qr_center);
    node->get_parameter("delta_height_qr_center", params.delta_height_qr_center);
    node->get_parameter("delta_width_circles",    params.delta_width_circles);
    node->get_parameter("delta_height_circles",   params.delta_height_circles);
    node->get_parameter("circle_radius",          params.circle_radius);
    node->get_parameter("min_detected_markers",   params.min_detected_markers);

    node->declare_parameter("output_path", std::string("/tmp/fast_calib_output"));
    node->get_parameter("output_path", params.output_path);

    node->declare_parameter("image_paths",  std::vector<std::string>{});
    node->declare_parameter("bag_paths",    std::vector<std::string>{});
    node->declare_parameter("lidar_topics", std::vector<std::string>{});
    std::vector<std::string> image_paths, bag_paths, lidar_topics;
    node->get_parameter("image_paths",  image_paths);
    node->get_parameter("bag_paths",    bag_paths);
    node->get_parameter("lidar_topics", lidar_topics);

    node->declare_parameter("x_mins", std::vector<double>{});
    node->declare_parameter("x_maxs", std::vector<double>{});
    node->declare_parameter("y_mins", std::vector<double>{});
    node->declare_parameter("y_maxs", std::vector<double>{});
    node->declare_parameter("z_mins", std::vector<double>{});
    node->declare_parameter("z_maxs", std::vector<double>{});
    std::vector<double> x_mins, x_maxs, y_mins, y_maxs, z_mins, z_maxs;
    node->get_parameter("x_mins", x_mins); node->get_parameter("x_maxs", x_maxs);
    node->get_parameter("y_mins", y_mins); node->get_parameter("y_maxs", y_maxs);
    node->get_parameter("z_mins", z_mins); node->get_parameter("z_maxs", z_maxs);

    size_t n = image_paths.size();
    if (n == 0)
    {
        RCLCPP_ERROR(node->get_logger(), "[Params]image_paths is empty,please check config file...");
        return params;
    }
    auto check = [&](size_t sz, const char* name)
    {
        if (sz != n)
        RCLCPP_ERROR(node->get_logger(), "[Params] %s number:(%zu) not matched with image_paths:(%zu)", name, sz, n);
    };
    check(bag_paths.size(),    "bag_paths");
    check(lidar_topics.size(), "lidar_topics");
    check(x_mins.size(), "x_mins"); check(x_maxs.size(), "x_maxs");
    check(y_mins.size(), "y_mins"); check(y_maxs.size(), "y_maxs");
    check(z_mins.size(), "z_mins"); check(z_maxs.size(), "z_maxs");

    for (size_t i = 0; i < n; i++)
    {
        SampleParams sp;
        sp.image_path  = image_paths[i];
        sp.bag_path    = bag_paths[i];
        sp.lidar_topic = lidar_topics[i];
        sp.x_min = x_mins[i]; sp.x_max = x_maxs[i];
        sp.y_min = y_mins[i]; sp.y_max = y_maxs[i];
        sp.z_min = z_mins[i]; sp.z_max = z_maxs[i];
        params.samples.push_back(sp);
        RCLCPP_INFO(rclcpp::get_logger("SampleParameter"), "*********************Sample [%zu]*********************", i);
        RCLCPP_INFO(rclcpp::get_logger("SampleParameter"), "Image:%s", sp.image_path.c_str());
        RCLCPP_INFO(rclcpp::get_logger("SampleParameter"), "LidarBag:%s", sp.bag_path.c_str());
        RCLCPP_INFO(rclcpp::get_logger("SampleParameter"), "LiDAR ROI: X[%.2f, %.2f] Y[%.2f, %.2f] Z[%.2f, %.2f]", sp.x_min,sp.x_max,sp.y_min,sp.y_max,sp.z_min,sp.z_max);
    }
    return params;
}


float computeReprojRMSE(const pcl::PointCloud<pcl::PointXYZ>::Ptr& lidar_centers, const pcl::PointCloud<pcl::PointXYZ>::Ptr& qr_centers,
                        const Eigen::Matrix4f& T, const cv::Mat& K, const cv::Mat& D, bool verbose = false, int sample_idx = -1)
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
            std::string pfx = (sample_idx >= 0)
                ? " Sample[" + std::to_string(sample_idx) + "] Circle[" + std::to_string(i) + "]"
                : " Circle[" + std::to_string(i) + "]";

            RCLCPP_INFO(rclcpp::get_logger("Reprojection"), "%s QR:(%f, %f), LiDAR:(%f, %f), Errpr: %f px", pfx.c_str(), qpx[0].x, qpx[0].y, lpx[0].x, lpx[0].y, err);
        }
    }
    return std::sqrt(sum_sq / n);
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


void projectPointCloudToImage(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud, 
                              const Eigen::Matrix4f& T, const cv::Mat& K, const cv::Mat& D,
                              const cv::Mat& image, pcl::PointCloud<pcl::PointXYZRGB>::Ptr& out)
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


void saveCalibrationResults(const Params& params, const Eigen::Matrix4f& T,
                            const pcl::PointCloud<pcl::PointXYZRGB>::Ptr& colored_cloud,
                            const cv::Mat& img, const std::string& name)
{
    if (colored_cloud->empty())
    {
        RCLCPP_ERROR(rclcpp::get_logger("saveCalibrationResults"), "Colored pcd is empty!");
        return;
    }
    std::string dir = params.output_path;
    if (dir.back() != '/') dir += '/';
    //多样本只需要保存一次外参文件，用同名重复保存覆盖
    std::string calib_file = "";
    bool ifSaveQr = true;
    if(name.find("multi") != std::string::npos)
    {
        calib_file = dir + "calib_result_multi.txt";
        ifSaveQr = false;
    }
    else
    {
        calib_file = dir + "calib_result_" + name + ".txt";
    }
    std::ofstream f(calib_file);
    if (f.is_open())
    {
        f << "# FAST-LIVO2 calibration format\n";
        f << "cam_model: Pinhole\ncam_width: " << img.cols
        << "\ncam_height: " << img.rows << "\nscale: 1.0\n";
        f << "cam_fx: " << params.fx << "\ncam_fy: " << params.fy << "\n";
        f << "cam_cx: " << params.cx << "\ncam_cy: " << params.cy << "\n";
        f << "cam_d0: " << params.k1 << "\ncam_d1: " << params.k2 << "\n";
        f << "cam_d2: " << params.p1 << "\ncam_d3: " << params.p2 << "\n";
        f << "\nRcl: [" << std::fixed << std::setprecision(6);
        for (int r=0;r<3;r++)
        {
            f << (r==0?"":" ") << std::setw(10) << T(r,0) << ", "
                << std::setw(10) << T(r,1) << ", "
                << std::setw(10) << T(r,2) << (r<2?",\n":"]\n");
        }
        f << "\nPcl: [" << std::setw(10) << T(0,3) << ", "
        << std::setw(10) << T(1,3) << ", " << std::setw(10) << T(2,3) << "]\n";
        f.close();
        RCLCPP_INFO(rclcpp::get_logger("SaveCalibrationResults"), "Calibration result saved: %s", calib_file.c_str());
    }
    pcl::io::savePCDFileASCII(dir + "colored_cloud_" + name + ".pcd", *colored_cloud);
    if(ifSaveQr)
    {
        cv::imwrite(dir + "qr_detect_" + name + ".png", img);
    }
    
    return;
}


void sortPatternCenters(pcl::PointCloud<pcl::PointXYZ>::Ptr pc, pcl::PointCloud<pcl::PointXYZ>::Ptr v, const std::string& axis_mode = "camera")
{
    // 0 -- 1
    // |    |
    // 3 -- 2
    if(pc->size() != 4) 
    {
        RCLCPP_ERROR(rclcpp::get_logger("SortCenters"), "Number of %s center points to be sorted is not 4.", axis_mode.c_str());
        return;
    }
    if (v->empty())
    {
        v->clear();
        v->reserve(4);
    }

    // Check axis mode
    bool is_lidar_mode = (axis_mode == "lidar");

    if (is_lidar_mode)
    {
        for (auto& point : pc->points) 
        {
            float x_new = -point.y;   // LiDAR Y → 相机 -X
            float y_new = -point.z;   // LiDAR Z → 相机 -Y
            float z_new = point.x;    // LiDAR X → 相机  Z

            point.x = x_new;
            point.y = y_new;
            point.z = z_new;
        }
    }

    // Transform points to polar coordinates
    pcl::PointCloud<pcl::PointXYZ>::Ptr spherical_centers(new pcl::PointCloud<pcl::PointXYZ>());
    int top_pt = 0;
    int index = 0;  // Auxiliar index to be used inside loop
    for (pcl::PointCloud<pcl::PointXYZ>::iterator pt = pc->points.begin();
    pt < pc->points.end(); pt++, index++) 
    {
        pcl::PointXYZ spherical_center;
        spherical_center.x = atan2(pt->y, pt->x);  // Horizontal
        spherical_center.y =
        atan2(sqrt(pt->x * pt->x + pt->y * pt->y), pt->z);  // Vertical
        spherical_center.z =
        sqrt(pt->x * pt->x + pt->y * pt->y + pt->z * pt->z);  // Range
        spherical_centers->push_back(spherical_center);

        if (spherical_center.y < spherical_centers->points[top_pt].y) 
        {
            top_pt = index;
        }
    }

    // Compute distances from top-most center to rest of points
    vector<double> distances;
    for (int i = 0; i < 4; i++)
    {
        pcl::PointXYZ pt = pc->points[i];
        pcl::PointXYZ upper_pt = pc->points[top_pt];
        distances.push_back(sqrt(pow(pt.x - upper_pt.x, 2) +
            pow(pt.y - upper_pt.y, 2) +
            pow(pt.z - upper_pt.z, 2)));
    }

    // Get indices of closest and furthest points
    int min_dist = (top_pt + 1) % 4, max_dist = top_pt;
    for (int i = 0; i < 4; i++)
    {
        if (i == top_pt) continue;
        if (distances[i] > distances[max_dist])
        {
            max_dist = i;
        }
        if (distances[i] < distances[min_dist])
        {
            min_dist = i;
        }
    }

    // Second highest point shoud be the one whose distance is the median value
    int top_pt2 = 6 - (top_pt + max_dist + min_dist);  // 0 + 1 + 2 + 3 = 6

    // Order upper row centers
    int lefttop_pt = top_pt;
    int righttop_pt = top_pt2;

    if (spherical_centers->points[top_pt].x < spherical_centers->points[top_pt2].x)
    {
        int aux = lefttop_pt;
        lefttop_pt = righttop_pt;
        righttop_pt = aux;
    }

    // Swap indices if target is located in the pi,-pi discontinuity
    double angle_diff = spherical_centers->points[lefttop_pt].x -
    spherical_centers->points[righttop_pt].x;
    if (angle_diff > M_PI - spherical_centers->points[lefttop_pt].x)
    {
        int aux = lefttop_pt;
        lefttop_pt = righttop_pt;
        righttop_pt = aux;
    }

    // Define bottom row centers using lefttop == top_pt as hypothesis
    int leftbottom_pt = min_dist;
    int rightbottom_pt = max_dist;

    // If lefttop != top_pt, swap indices
    if (righttop_pt == top_pt)
    {
        leftbottom_pt = max_dist;
        rightbottom_pt = min_dist;
    }

    // Fill vector with sorted centers
    v->push_back(pc->points[lefttop_pt]);
    v->push_back(pc->points[righttop_pt]);
    v->push_back(pc->points[rightbottom_pt]);
    v->push_back(pc->points[leftbottom_pt]);

    if (is_lidar_mode) 
    {
        for (auto& point : v->points)
        {
            float x_new = point.z;  
            float y_new = -point.x; 
            float z_new = -point.y;
            point.x = x_new;
            point.y = y_new;
            point.z = z_new;
        }
    }

    return;
}



// 输出顺序：左上(0) 右上(1) 右下(2) 左下(3) 
void sortCentersByPCA(const pcl::PointCloud<pcl::PointXYZ>::Ptr& input, pcl::PointCloud<pcl::PointXYZ>::Ptr& output, Eigen::Vector3f &world_up)
{
    if (input->size() != 4)
    {
        RCLCPP_INFO(rclcpp::get_logger("SaveCalibrationResults"), "sortCentersByPCA: need exactly 4 points");
        return;
    }

    Eigen::Vector3f centroid(0, 0, 0);
    for (const auto& p : *input)
        centroid += Eigen::Vector3f(p.x, p.y, p.z);
    centroid /= 4.0f;

    //PCA求平面内两个主方向
    Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
    for (const auto& p : *input)
    {
        Eigen::Vector3f d = Eigen::Vector3f(p.x, p.y, p.z) - centroid;
        cov += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eig(cov);
    //特征值从小到大，最大的两个对应平面内主方向
    Eigen::Vector3f axis1 = eig.eigenvectors().col(2);  // 第一主方向（较长轴）
    Eigen::Vector3f axis2 = eig.eigenvectors().col(1);  // 第二主方向（较短轴）

    //将4个圆心投影到 (axis1, axis2) 坐标系，记录投影坐标用于排序
    struct PtWithProj {
        pcl::PointXYZ pt;
        float u, v;  //在axis1,axis2上的投影
    };
    std::vector<PtWithProj> pts;
    for (const auto& p : *input)
    {
        Eigen::Vector3f d = Eigen::Vector3f(p.x, p.y, p.z) - centroid;
        pts.push_back({p, d.dot(axis1), d.dot(axis2)});
    }

    /** 
     * axis1 方向朝"右"，axis2 方向朝"上":
     *      axis1 应使 u 的方差分布与 delta_width 对应
     *      如果 axis1 方向朝左（u值：左正右负），翻转 axis1
     *      简单判断：让 u 均值为正的点在右侧
     *      更鲁棒方法：让 axis2 朝向"相机/世界的上方"
     *      统一用一个参数传入"上方向"
     **/
    //将 world_up 投影到平面（去掉法向量分量）
    Eigen::Vector3f normal = eig.eigenvectors().col(0);  // 最小特征值=法向量
    Eigen::Vector3f up_in_plane = world_up - world_up.dot(normal) * normal;
    up_in_plane.normalize();

    //axis2如果和up_in_plane反向就翻转
    if (axis2.dot(up_in_plane) < 0) axis2 = -axis2;
    // axis1如果和 axis2叉积后法向量反向，也要修正（保持右手系）
    if (axis1.dot(normal.cross(axis2)) < 0) axis1 = -axis1;  //让 axis1朝"右"

    //重新计算投影（axis方向可能被翻转了）
    for (auto& pwp : pts)
    {
        Eigen::Vector3f d = Eigen::Vector3f(pwp.pt.x, pwp.pt.y, pwp.pt.z) - centroid;
        pwp.u = d.dot(axis1);  // u 正 = 右
        pwp.v = d.dot(axis2);  // v 正 = 上
    }

    //左上: u<0, v>0    右上: u>0, v>0
    //右下: u>0, v<0    左下: u<0, v<0
    output->clear();
    output->resize(4);
    for (const auto& pwp : pts)
    {
        bool is_right = pwp.u > 0;
        bool is_upper = pwp.v > 0;
        if (!is_right &&  is_upper) output->points[0] = pwp.pt;  // 左上
        if ( is_right &&  is_upper) output->points[1] = pwp.pt;  // 右上
        if ( is_right && !is_upper) output->points[2] = pwp.pt;  // 右下
        if (!is_right && !is_upper) output->points[3] = pwp.pt;  // 左下
    }
}


// mount_side_sign: 雷达端传入，+1 表示 X大=右（right安装），-1 表示 X大=左（left安装）
//   雷达端 right安装: sortCenters(input, output, Eigen::Vector3f(0,0,1),  1)
//   雷达端 left安装:  sortCenters(input, output, Eigen::Vector3f(0,0,1), -1)
//   相机端:           sortCenters(input, output, Eigen::Vector3f(0,-1,0), 0)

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
    //确定"上"方向：world_up 中绝对值最大的分量轴,以及该轴上值大的一侧是否为"上"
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
    // world_up[up_axis] > 0 表示该轴正方向=上，< 0 表示负方向=上
    bool up_is_positive = (world_up[up_axis] > 0.0f);

    //确定"左右"方向：剩余两轴中排除深度轴（Y轴一般是深度）
    //up_axis 已用，深度轴 = Y(1) 通常变化最小，剩下的就是左右轴
    //用质心偏差最大的非up轴作为左右轴（更鲁棒）
    Eigen::Vector3f spread(0, 0, 0);
    for (const auto& p : *input)
    {
        Eigen::Vector3f d = Eigen::Vector3f(p.x, p.y, p.z) - centroid;
        for (int i = 0; i < 3; ++i)
            spread[i] += d[i] * d[i];
    }
    spread[up_axis] = -1.0f;  // 排除up轴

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

    //x_sign != 0: 雷达端显式指定（+1=X大为右，-1=X大为左）
    //x_sign == 0: 相机端，X小为左（lr_axis必然是X轴，正方向=右）
    bool right_is_positive;
    if (x_sign != 0)
    {
        right_is_positive = (x_sign > 0);
    }
    else
    {
        // 相机端固定：lr_axis=X，X大=右
        right_is_positive = true;
    }

    //按象限分配，输出顺序：左上(0) 右上(1) 右下(2) 左下(3)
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
        // Check if candidates are at 5% of target's diagonal/2 to their centroid
        for (auto& p:_cands)
        {
            cc->push_back(p);
            float d=dist(_center,p);
            if(fabs(d-_diag/2.) / (_diag/2.) > GEOMETRY_TOLERANCE) return false;
        }

        //Check perimeter
        auto sc = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        sortPatternCenters(cc,sc,"camera");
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

#endif
