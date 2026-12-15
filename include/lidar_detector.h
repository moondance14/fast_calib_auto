#ifndef _LIDAR_DETECTOR_H_
#define _LIDAR_DETECTOR_H_

#include <vector>
#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/features/boundary.h>
#include <pcl/features/normal_3d.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/passthrough.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/conditional_removal.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/registration/transformation_estimation_svd.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/segmentation/extract_clusters.h>

#include "utils.h"


class LidarDetector
{
private:
    struct CalibBoardParams
    {
        double circle_radius        = 0.12;  //圆孔半径 [m]
        double delta_width_circles  = 0.50;  //两列圆心横向间距 [m]
        double delta_height_circles = 0.40;  //两行圆心纵向间距 [m]
    };

    const float board_size_length   = 1.4f;
    const float board_size_width    = 1.0f;
    const float board_thickness     = 0.3f;
    const float distance_threshold  = 0.025f;
    const float margin_             = 0.01f;
    int   x_sign                    = 1;
    const char* label[4]            = {"左上", "右上", "左下", "右下"};
    double x_min_, x_max_, y_min_, y_max_, z_min_, z_max_;
    double preset_y_min, preset_y_max, intensity_thresh;
    double preset_x_min, preset_x_max, preset_z_min, preset_z_max;
    CalibBoardParams board;
    pcl::PointCloud<pcl::PointXYZI>::Ptr origin_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr filtered_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr identity_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr plane_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr plane_inliers_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  center_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  aligned_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  edge_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  center_z0_cloud_;
public:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr origin_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr filtered_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr identity_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr plane_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr center_pub_;

    LidarDetector(std::shared_ptr<rclcpp::Node> node, const Params& params, const SampleParams& sp)
        : origin_cloud_    (new pcl::PointCloud<pcl::PointXYZI>),
          filtered_cloud_  (new pcl::PointCloud<pcl::PointXYZI>),
          identity_cloud_  (new pcl::PointCloud<pcl::PointXYZI>),
          plane_cloud_     (new pcl::PointCloud<pcl::PointXYZI>),
          center_cloud_    (new pcl::PointCloud<pcl::PointXYZ>),
          plane_inliers_   (new pcl::PointCloud<pcl::PointXYZI>),
          aligned_cloud_   (new pcl::PointCloud<pcl::PointXYZ>),
          edge_cloud_      (new pcl::PointCloud<pcl::PointXYZ>),
          center_z0_cloud_ (new pcl::PointCloud<pcl::PointXYZ>)
    {
        preset_y_min                = sp.y_min;
        preset_y_max                = sp.y_max;
        preset_x_min                = params.x_min;
        preset_x_max                = params.x_max;
        preset_z_min                = params.z_min;
        preset_z_max                = params.z_max;
        intensity_thresh            = sp.intensity_threshold;
        board.circle_radius         = params.circle_radius;
        board.delta_width_circles   = params.delta_width_circles;
        board.delta_height_circles  = params.delta_height_circles;
        x_sign                      = params.x_sign; 
        origin_pub_                 = node->create_publisher<sensor_msgs::msg::PointCloud2>("origin_cloud",   1);
        filtered_pub_               = node->create_publisher<sensor_msgs::msg::PointCloud2>("range_cloud",    1);
        identity_pub_               = node->create_publisher<sensor_msgs::msg::PointCloud2>("identity_cloud", 1);
        plane_pub_                  = node->create_publisher<sensor_msgs::msg::PointCloud2>("plane_cloud",    1);
        center_pub_                 = node->create_publisher<sensor_msgs::msg::PointCloud2>("center_cloud",   1);
    }

    bool estimateCentersFromNormal(Eigen::Vector3f& centroid, Eigen::Vector3f& normal, CalibBoardParams& board, 
                                   int x_sign, pcl::PointCloud<pcl::PointXYZ>::Ptr& center_cloud)
    {
        Eigen::Vector3f n = normal.normalized();
        Eigen::Vector3f global_up(0.0f, 0.0f, 1.0f);  // 雷达坐标系Z朝上
        Eigen::Vector3f board_short = global_up - global_up.dot(n) * n;
        //如果标定板几乎水平（法向量接近Z轴），投影接近零向量需要fallback
        if (board_short.norm() < 0.1f)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetector"), "Board nearly horizontal, using Y-axis as fallback.");
            Eigen::Vector3f global_y(0.0f, 1.0f, 0.0f);
            board_short = global_y - global_y.dot(n) * n;
        }
        board_short.normalize();
        //确保纵轴朝上
        if (board_short.z() < 0) board_short = -board_short;
        Eigen::Vector3f board_long = board_short.cross(n).normalized();
        if (x_sign > 0 && board_long.x() < 0) board_long = -board_long;
        if (x_sign < 0 && board_long.x() > 0) board_long = -board_long;
        board_short = n.cross(board_long).normalized();
        if (board_short.z() < 0) board_short = -board_short;
        float hw = float(board.delta_width_circles)  / 2.0f;
        float hh = float(board.delta_height_circles) / 2.0f;
        struct CircleDef { float u; float v; const char* label; };
        std::vector<CircleDef> defs = {
            {-hw, +hh, "左上"},
            {+hw, +hh, "右上"},
            {-hw, -hh, "左下"},
            {+hw, -hh, "右下"},
        };
        center_cloud->clear();
        for (const auto& def : defs)
        {
            Eigen::Vector3f c = centroid + def.u * board_long + def.v * board_short;
            center_cloud->push_back(pcl::PointXYZ(c.x(), c.y(), c.z()));
            //RCLCPP_INFO(rclcpp::get_logger("AutoROI"), "  [%s] (%.4f, %.4f, %.4f)", def.label, c.x(), c.y(), c.z());
        }

        return true;
    }

    //PCA方向修正 +1: X大=左，-1: X大=右
    bool estimateCentersFromPlane()  
    {
        if (plane_inliers_->size() < 200)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetector"), "plane_cloud too small: %zu", plane_inliers_->size());
            return false;
        }

        Eigen::Vector4f centroid4_refined;
        pcl::compute3DCentroid(*plane_inliers_, centroid4_refined);
        Eigen::Vector3f centroid(centroid4_refined.x(), centroid4_refined.y(), centroid4_refined.z());

        Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
        for(const auto& p : *plane_inliers_)
        {
            Eigen::Vector3f d(p.x-centroid.x(), p.y-centroid.y(), p.z-centroid.z());
            cov += d * d.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eig(cov);
        Eigen::Vector3f normal      = eig.eigenvectors().col(0);
        Eigen::Vector3f board_long  = eig.eigenvectors().col(2);
        Eigen::Vector3f board_short = eig.eigenvectors().col(1);

        //修正轴方向符号,法向量朝向雷达原点
        if (normal.dot(-centroid) < 0) normal = -normal;
        //横轴朝向：x_sign决定
        //x_sign > 0: 左
        //x_sign < 0: 右
        int x_flag = -1 * x_sign;
        if (x_flag > 0 && board_long.x() < 0) board_long = -board_long;
        if (x_flag < 0 && board_long.x() > 0) board_long = -board_long;
        //纵轴朝上：Z大=上方
        if (board_short.z() < 0) board_short = -board_short;
        //验证推算出的板尺寸
        float half_w = 0.0f, half_h = 0.0f;
        for(const auto& p : *plane_inliers_)
        {
            Eigen::Vector3f d(p.x - centroid.x(), p.y - centroid.y(), p.z - centroid.z());
            half_w = std::max(half_w, std::fabs(d.dot(board_long)));
            half_h = std::max(half_h, std::fabs(d.dot(board_short)));
        }

        // float expect_half_w = float(board.delta_width_circles  / 2.0 + board.circle_radius);
        // float expect_half_h = float(board.delta_height_circles / 2.0 + board.circle_radius);

        // RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),
        //     "Board size: w=%.3f (expect~%.3f) h=%.3f (expect~%.3f)",
        //     half_w*2, expect_half_w*2, half_h*2, expect_half_h*2);

        // //检查尺寸偏差
        // const float tol = 0.05f;
        // if (std::fabs(half_w*2 - expect_half_w*2) > tol || std::fabs(half_h*2 - expect_half_h*2) > tol)
        // {
        //     RCLCPP_WARN(rclcpp::get_logger("LidarDetector"), "Board size mismatch, check ROI or PCA axes.");
        // }

        //用设计参数沿主轴方向硬推4个圆心（直接在3D空间里算）
        float hw = float(board.delta_width_circles)  / 2.0f;
        float hh = float(board.delta_height_circles) / 2.0f;

        //4个圆心相对板中心的3D偏移
        std::vector<Eigen::Vector3f> offsets = {
            -hw * board_long + hh * board_short,  // 左上
            hw  * board_long + hh * board_short,  // 右上
            -hw * board_long - hh * board_short,  // 左下
            hw  * board_long - hh * board_short,  // 右下
        };

        center_cloud_->clear();
        const char* label[] = {"左上","右上","左下","右下"};
        for (size_t i = 0; i < offsets.size(); ++i)
        {
            Eigen::Vector3f c = centroid + offsets[i];
            center_cloud_->push_back(pcl::PointXYZ(c.x(), c.y(), c.z()));
        }
        *plane_cloud_ = *plane_inliers_;

        return true;
    }

    bool autoDetectROI(pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud)
    {
        //默认范围直通滤波
        pcl::PassThrough<pcl::PointXYZI> pass;
        pass.setInputCloud(cloud);
        pass.setFilterFieldName("x"); pass.setFilterLimits(preset_x_min, preset_x_max);
        pass.filter(*filtered_cloud_);
        pass.setInputCloud(filtered_cloud_);
        pass.setFilterFieldName("y"); pass.setFilterLimits(preset_y_min, preset_y_max);//X、Z范围基本固定，Y轴用传递参数配置粗略范围
        pass.filter(*filtered_cloud_);
        pass.setInputCloud(filtered_cloud_);
        pass.setFilterFieldName("z"); pass.setFilterLimits(preset_z_min, preset_z_max);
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
        //缓存内点，找圆心的时候复用
        pcl::ExtractIndices<pcl::PointXYZI> ext;
        ext.setInputCloud(plane);
        ext.setIndices(inliers);
        ext.filter(*plane_inliers_);

        if (plane_ratio < 0.8f) return false;

        //用平面方程过滤掉附近的杂点
        float a = coeff->values[0], b = coeff->values[1];
        float c = coeff->values[2], d = coeff->values[3];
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
        float xmin = 1e9, xmax = -1e9;
        float ymin = 1e9, ymax = -1e9;
        float zmin = 1e9, zmax = -1e9;
        for (const auto& p : *plane_cloud_)
        {
            xmin=std::min(xmin, p.x); xmax=std::max(xmax, p.x);
            ymin=std::min(ymin, p.y); ymax=std::max(ymax, p.y);
            zmin=std::min(zmin, p.z); zmax=std::max(zmax, p.z);
        }

        std::vector<float> dims = {
            xmax - xmin,  //长
            zmax - zmin,  //宽
            ymax - ymin,  //厚
        };

        RCLCPP_INFO(rclcpp::get_logger("AutoROI"), "Dims: %.3f %.3f %.3f",dims[0], dims[1], dims[2]);

        x_min_ = xmin - margin_;
        x_max_ = xmax + margin_;
        y_min_ = ymin - margin_;
        y_max_ = ymax + margin_;
        z_min_ = zmin - margin_;
        z_max_ = zmax + margin_;

        RCLCPP_INFO(rclcpp::get_logger("AutoROI"),
            "Auto ROI: X[%.3f, %.3f] Y[%.3f, %.3f] Z[%.3f, %.3f]",
            x_min_, x_max_, y_min_, y_max_, z_min_, z_max_);

#if 1
        //用质心和法向量直接推4个圆心
        Eigen::Vector4f centroid4_refined;
        pcl::compute3DCentroid(*plane_inliers_, centroid4_refined);
        Eigen::Vector3f centroid(centroid4_refined.x(), centroid4_refined.y(), centroid4_refined.z());
        RCLCPP_INFO(rclcpp::get_logger("AutoROI"), "Centroid:[%f, %f, %f]", centroid4_refined.x(), centroid4_refined.y(), centroid4_refined.z());
        Eigen::Vector3f normal(a, b, c);
        estimateCentersFromNormal(centroid, normal, board, x_sign, center_cloud_);
#endif

        return true;
    }

    void detect_circle(pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud)
    {
        //自动检测ROI范围，分割平面点
        bool ret = autoDetectROI(cloud);
        if(!ret)
        {
            RCLCPP_ERROR(rclcpp::get_logger("LidarDetector"), "pointcloud roi autodetect failed.");
        }

#if 0
        //从平面点云推算圆心关键点
        ret = estimateCentersFromPlane();
        if(!ret)
        {
            RCLCPP_ERROR(rclcpp::get_logger("LidarDetector"), "estimate circle centers failed.");
        }
#endif
        //圆心排序，和图像端的圆心顺序对齐
        Eigen::Vector3f world_up(0, 0, 1);
        pcl::PointCloud<pcl::PointXYZ>::Ptr  ordered_centers(new pcl::PointCloud<pcl::PointXYZ>);
        sortCenters(center_cloud_, ordered_centers, world_up, x_sign);
        center_cloud_->clear();
        for (int i = 0; i < 4; ++i)
        {
            center_cloud_->push_back(ordered_centers->points[i]);
        }

        return;
    }

    pcl::PointCloud<pcl::PointXYZI>::Ptr getOriginCloud()    const { return origin_cloud_;  }
    pcl::PointCloud<pcl::PointXYZI>::Ptr getFilteredCloud()  const { return filtered_cloud_;}
    pcl::PointCloud<pcl::PointXYZI>::Ptr getIdentityCloud()  const { return identity_cloud_;}
    pcl::PointCloud<pcl::PointXYZI>::Ptr getPlaneCloud()     const { return plane_cloud_;   }
    pcl::PointCloud<pcl::PointXYZ>::Ptr  getCenterCloud()    const { return center_cloud_;  }
};

typedef std::shared_ptr<LidarDetector> LidarDetectorPtr;

#endif