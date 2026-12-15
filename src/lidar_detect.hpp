#ifndef LIDAR_DETECT_HPP
#define LIDAR_DETECT_HPP

#include <sensor_msgs/msg/point_cloud2.hpp>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/conditional_removal.h>
#include "common_lib.h"

class LidarDetect
{
private:
    double x_min_, x_max_, y_min_, y_max_, z_min_, z_max_;
    double circle_radius_;

    pcl::PointCloud<pcl::PointXYZI>::Ptr filtered_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr plane_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr aligned_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr edge_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr center_z0_cloud_;
public:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr filtered_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr plane_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr aligned_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr edge_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr center_z0_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr center_pub_;

    LidarDetect(std::shared_ptr<rclcpp::Node> node, const Params& params, const SampleParams& sp)
        : filtered_cloud_(new pcl::PointCloud<pcl::PointXYZI>),
          plane_cloud_(new pcl::PointCloud<pcl::PointXYZI>),
          aligned_cloud_(new pcl::PointCloud<pcl::PointXYZI>),
          edge_cloud_(new pcl::PointCloud<pcl::PointXYZI>),
          center_z0_cloud_(new pcl::PointCloud<pcl::PointXYZ>)
    {
        x_min_ = sp.x_min; x_max_ = sp.x_max;
        y_min_ = sp.y_min; y_max_ = sp.y_max;
        z_min_ = sp.z_min; z_max_ = sp.z_max;
        circle_radius_ = params.circle_radius;

        filtered_pub_  = node->create_publisher<sensor_msgs::msg::PointCloud2>("filtered_cloud",  1);
        plane_pub_     = node->create_publisher<sensor_msgs::msg::PointCloud2>("plane_cloud",     1);
        aligned_pub_   = node->create_publisher<sensor_msgs::msg::PointCloud2>("aligned_cloud",   1);
        edge_pub_      = node->create_publisher<sensor_msgs::msg::PointCloud2>("edge_cloud",      1);
        center_z0_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("center_z0_cloud", 10);
        center_pub_    = node->create_publisher<sensor_msgs::msg::PointCloud2>("center_cloud",    10);
    }

    void filterWithIntensity(pcl::PointCloud<pcl::PointXYZI>::Ptr &input_pcl)
    {
        pcl::ConditionalRemoval<pcl::PointXYZI> filtered;
        pcl::ConditionAnd<pcl::PointXYZI>::Ptr field(new pcl::ConditionAnd<pcl::PointXYZI>);
        field->addComparison(pcl::FieldComparison<pcl::PointXYZI>::ConstPtr(new pcl::FieldComparison<pcl::PointXYZI>("intensity", pcl::ComparisonOps::GT, 3)));
        filtered.setCondition(field);
        filtered.setInputCloud(input_pcl);
        filtered.setKeepOrganized(false);
        filtered.filter(*input_pcl);

        return;
    }

    void detect_lidar(pcl::PointCloud<pcl::PointXYZI>::Ptr cloud, pcl::PointCloud<pcl::PointXYZ>::Ptr center_cloud)
    {
        //intensity filter
        filterWithIntensity(cloud);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),"Intensity filtered: %ld points", cloud->size()); 
        //1roi filter
        filtered_cloud_->clear();
        filtered_cloud_->reserve(cloud->size());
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
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),"ROI filtered: %ld points", filtered_cloud_->size());

        //2voxel down samples
        pcl::VoxelGrid<pcl::PointXYZI> vg;
        vg.setInputCloud(filtered_cloud_);
        vg.setLeafSize(0.005f, 0.005f, 0.005f);
        vg.filter(*filtered_cloud_);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),"voxel down-samples: %ld points", filtered_cloud_->size());
        //plane segment
        plane_cloud_->clear();
        plane_cloud_->reserve(filtered_cloud_->size());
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
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),"plane: %ld points", plane_cloud_->size());

        //3rotate to Z=0
        aligned_cloud_->clear();
        aligned_cloud_->reserve(plane_cloud_->size());
        Eigen::Vector3d normal(coeff->values[0], coeff->values[1], coeff->values[2]);
        normal.normalize();
        Eigen::Vector3d z_axis(0, 0, 1);
        Eigen::Vector3d axis  = normal.cross(z_axis);
        double angle = acos(normal.dot(z_axis));
        Eigen::AngleAxisd rot(angle, axis);
        Eigen::Matrix3d R = rot.toRotationMatrix();
        float avg_z = 0; int cnt = 0;
        for (const auto& pt : *plane_cloud_)
        {
            Eigen::Vector3d p(pt.x, pt.y, pt.z);
            Eigen::Vector3d ap = R * p;
            aligned_cloud_->push_back(pcl::PointXYZI(ap.x(), ap.y(), 0.0));
            avg_z += ap.z(); cnt++;
        }
        avg_z /= cnt;

        //4estimate edge
        edge_cloud_->clear();
        edge_cloud_->reserve(aligned_cloud_->size());
        pcl::NormalEstimation<pcl::PointXYZI, pcl::Normal> ne;
        pcl::PointCloud<pcl::Normal>::Ptr norms(new pcl::PointCloud<pcl::Normal>);
        ne.setInputCloud(aligned_cloud_);
        ne.setRadiusSearch(0.03);
        ne.compute(*norms);
        pcl::PointCloud<pcl::Boundary> bnd;
        pcl::BoundaryEstimation<pcl::PointXYZI, pcl::Normal, pcl::Boundary> be;
        be.setInputCloud(aligned_cloud_);
        be.setInputNormals(norms);
        be.setRadiusSearch(0.03);
        be.setAngleThreshold(M_PI / 4);
        be.compute(bnd);
        for (size_t i = 0; i < aligned_cloud_->size(); ++i)
        if (bnd.points[i].boundary_point > 0)
        {
            edge_cloud_->push_back(aligned_cloud_->points[i]);
        }
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),"edges: %ld", edge_cloud_->size());
        //5cluster
        pcl::search::KdTree<pcl::PointXYZI>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZI>);
        tree->setInputCloud(edge_cloud_);
        std::vector<pcl::PointIndices> clusters;
        pcl::EuclideanClusterExtraction<pcl::PointXYZI> ec;
        ec.setClusterTolerance(0.03); //0.02
        ec.setMinClusterSize(30);
        ec.setMaxClusterSize(1000);
        ec.setSearchMethod(tree);
        ec.setInputCloud(edge_cloud_);
        ec.extract(clusters);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"),"clusters: %ld", clusters.size());

        //6estimate circle
        center_z0_cloud_->clear();
        center_z0_cloud_->reserve(4);
        Eigen::Matrix3d R_inv = R.inverse();

        for (size_t i = 0; i < clusters.size(); ++i)
        {
            pcl::PointCloud<pcl::PointXYZI>::Ptr cl(new pcl::PointCloud<pcl::PointXYZI>);
            for (const auto& idx : clusters[i].indices)
            {
                cl->push_back(edge_cloud_->points[idx]);
            }

            pcl::ModelCoefficients::Ptr cc(new pcl::ModelCoefficients);
            pcl::PointIndices::Ptr ci(new pcl::PointIndices);
            pcl::SACSegmentation<pcl::PointXYZI> cseg;
            cseg.setOptimizeCoefficients(true);
            cseg.setModelType(pcl::SACMODEL_CIRCLE2D);
            cseg.setMethodType(pcl::SAC_RANSAC);
            cseg.setDistanceThreshold(0.01);
            cseg.setMaxIterations(1000);
            cseg.setInputCloud(cl);
            cseg.segment(*ci, *cc);

            if (ci->indices.empty()) continue;

            double err = 0.0;
            for (const auto& idx : ci->indices)
            {
                double dx = cl->points[idx].x - cc->values[0];
                double dy = cl->points[idx].y - cc->values[1];
                err += fabs(sqrt(dx*dx + dy*dy) - circle_radius_);
            }
            err /= ci->indices.size();
            std::cout << err << std::endl;
            if (err < 0.013)
            {
                pcl::PointXYZ cz0(cc->values[0], cc->values[1], 0.0);
                center_z0_cloud_->push_back(cz0);
                Eigen::Vector3d ap(cz0.x, cz0.y, cz0.z + avg_z);
                Eigen::Vector3d op = R_inv * ap;
                center_cloud->push_back(pcl::PointXYZ(op.x(), op.y(), op.z()));
            }
        }
        RCLCPP_INFO(rclcpp::get_logger("LidarDetect"), "最终检测到圆心: %zu / 4", center_cloud->size());
    }

    pcl::PointCloud<pcl::PointXYZI>::Ptr getFilteredCloud() const { return filtered_cloud_; }
    pcl::PointCloud<pcl::PointXYZI>::Ptr getPlaneCloud()    const { return plane_cloud_; }
    pcl::PointCloud<pcl::PointXYZI>::Ptr getAlignedCloud()  const { return aligned_cloud_; }
    pcl::PointCloud<pcl::PointXYZI>::Ptr getEdgeCloud()     const { return edge_cloud_; }
    pcl::PointCloud<pcl::PointXYZ>::Ptr getCenterZ0Cloud() const { return center_z0_cloud_; }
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
 
 
class LidarDetector
{
private:
    double x_min_, x_max_, y_min_, y_max_, z_min_, z_max_;
    CalibBoardParams board_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr filtered_cloud_;
    pcl::PointCloud<pcl::PointXYZI>::Ptr plane_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  aligned_cloud_;
    pcl::PointCloud<pcl::PointXYZ>::Ptr  center_z0_cloud_;
public:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr filtered_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr plane_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr aligned_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr center_z0_pub_;
 
    LidarDetector(std::shared_ptr<rclcpp::Node> node, const Params& params, const SampleParams& sp)
        : filtered_cloud_ (new pcl::PointCloud<pcl::PointXYZI>),
          plane_cloud_    (new pcl::PointCloud<pcl::PointXYZI>),
          aligned_cloud_  (new pcl::PointCloud<pcl::PointXYZ>),
          center_z0_cloud_(new pcl::PointCloud<pcl::PointXYZ>)
    {
        x_min_ = sp.x_min; x_max_ = sp.x_max;
        y_min_ = sp.y_min; y_max_ = sp.y_max;
        z_min_ = sp.z_min; z_max_ = sp.z_max;
        board_.circle_radius = params.circle_radius;
        board_.delta_width_circles = params.delta_width_circles;
        board_.delta_height_circles = params.delta_height_circles; 
        filtered_pub_  = node->create_publisher<sensor_msgs::msg::PointCloud2>("filtered_cloud",  1);
        plane_pub_     = node->create_publisher<sensor_msgs::msg::PointCloud2>("plane_cloud",     1);
        aligned_pub_   = node->create_publisher<sensor_msgs::msg::PointCloud2>("aligned_cloud",   1);
        center_z0_pub_ = node->create_publisher<sensor_msgs::msg::PointCloud2>("center_z0_cloud", 1);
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

    bool estimateCentersFromPlane(
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& plane_cloud,
        const CalibBoardParams& board,
        pcl::PointCloud<pcl::PointXYZ>::Ptr& center_cloud,
        int x_sign)  // +1: X大=右，-1: X大=左（安装方向参数）
    {
        if (plane_cloud->size() < 200)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetector"),
                "plane_cloud too small: %zu", plane_cloud->size());
            return false;
        }

        //去除离群点
        pcl::PointCloud<pcl::PointXYZI>::Ptr clean(new pcl::PointCloud<pcl::PointXYZI>);
        pcl::StatisticalOutlierRemoval<pcl::PointXYZI> sor;
        sor.setInputCloud(plane_cloud);
        sor.setMeanK(20);
        sor.setStddevMulThresh(2.0);
        sor.filter(*clean);

        //粗质心 + 粗PCA
        Eigen::Vector4f centroid4_rough;
        pcl::compute3DCentroid(*clean, centroid4_rough);
        Eigen::Vector3f centroid_rough(centroid4_rough.x(), centroid4_rough.y(), centroid4_rough.z());

        Eigen::Matrix3f cov_rough = Eigen::Matrix3f::Zero();
        for (const auto& p : *clean)
        {
            Eigen::Vector3f d(p.x-centroid_rough.x(), p.y-centroid_rough.y(), p.z-centroid_rough.z());
            cov_rough += d * d.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eig_rough(cov_rough);
        Eigen::Vector3f bl = eig_rough.eigenvectors().col(2);
        Eigen::Vector3f bs = eig_rough.eigenvectors().col(1);
        if (std::fabs(bl.z()) > std::fabs(bs.z())) std::swap(bl, bs);
        if (bs.z() < 0) bs = -bs;

        //投影到主轴
        std::vector<float> proj_long, proj_short;
        for (const auto& p : *clean)
        {
            Eigen::Vector3f d(p.x-centroid_rough.x(), p.y-centroid_rough.y(), p.z-centroid_rough.z());
            proj_long.push_back(d.dot(bl));
            proj_short.push_back(d.dot(bs));
        }

        //分位数中点修正质心
        auto percentile = [](std::vector<float>& v, float p) -> float {
            std::sort(v.begin(), v.end());
            int idx = std::clamp(int(p * float(v.size())), 0, int(v.size())-1);
            return v[idx];
        };

        float long_lo       = percentile(proj_long,  0.05f);
        float long_hi       = percentile(proj_long,  0.95f);
        float short_lo      = percentile(proj_short, 0.05f);
        float short_hi      = percentile(proj_short, 0.95f);
        float offset_long   = (long_lo  + long_hi)  / 2.0f;
        float offset_short  = (short_lo + short_hi) / 2.0f;

        Eigen::Vector3f centroid = centroid_rough + offset_long  * bl + offset_short * bs;

        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),
            "Centroid correction: long_offset=%.4f short_offset=%.4f", offset_long, offset_short);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),
            "Refined range: long=[%.3f, %.3f] short=[%.3f, %.3f]", long_lo, long_hi, short_lo, short_hi);

        //精确PCA（用修正后的质心重新算协方差）
        Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
        for (const auto& p : *clean)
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
        if (x_sign > 0 && board_long.x() < 0) board_long = -board_long;
        if (x_sign < 0 && board_long.x() > 0) board_long = -board_long;
        //纵轴朝上：Z大=上方
        if (board_short.z() < 0) board_short = -board_short;
        //验证推算出的板尺寸
        float half_w = 0.0f, half_h = 0.0f;
        for (const auto& p : *clean)
        {
            Eigen::Vector3f d(p.x - centroid.x(), p.y - centroid.y(), p.z - centroid.z());
            half_w = std::max(half_w, std::fabs(d.dot(board_long)));
            half_h = std::max(half_h, std::fabs(d.dot(board_short)));
        }

        float expect_half_w = float(board.delta_width_circles  / 2.0 + board.circle_radius + 0.01);
        float expect_half_h = float(board.delta_height_circles / 2.0 + board.circle_radius + 0.01);

        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),
            "Board size: w=%.3f (expect~%.3f) h=%.3f (expect~%.3f)",
            half_w*2, expect_half_w*2, half_h*2, expect_half_h*2);

        //尺寸偏差太大说明ROI不干净或PCA方向算错
        const float tol = 0.03f;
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

        center_cloud->clear();
        const char* label[] = {"左上","右上","左下","右下"};
        for (size_t i = 0; i < offsets.size(); ++i)
        {
            Eigen::Vector3f c = centroid + offsets[i];
            center_cloud->push_back(pcl::PointXYZ(c.x(), c.y(), c.z()));
            RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),
                "  [%s] (%.4f, %.4f, %.4f)", label[i], c.x(), c.y(), c.z());
        }

        float proj_long_min=1e9, proj_long_max=-1e9;
        float proj_short_min=1e9, proj_short_max=-1e9;
        for (const auto& p : *clean)
        {
            Eigen::Vector3f d(p.x-centroid.x(), p.y-centroid.y(), p.z-centroid.z());
            float u = d.dot(board_long);
            float v = d.dot(board_short);
            proj_long_min  = std::min(proj_long_min,  u);
            proj_long_max  = std::max(proj_long_max,  u);
            proj_short_min = std::min(proj_short_min, v);
            proj_short_max = std::max(proj_short_max, v);
        }
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Proj range: long=[%.3f, %.3f] size=%.3f (expect~%.3f)",
            proj_long_min, proj_long_max, proj_long_max-proj_long_min, float(board.delta_width_circles + board.circle_radius*2 + 0.01));
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Proj range: short=[%.3f, %.3f] size=%.3f (expect~%.3f)",
            proj_short_min, proj_short_max, proj_short_max-proj_short_min, float(board.delta_height_circles + board.circle_radius*2 + 0.01));

        return true;
    }

    void detect_lidar(pcl::PointCloud<pcl::PointXYZI>::Ptr cloud, pcl::PointCloud<pcl::PointXYZ>::Ptr center_cloud)
    {
        //强度滤波 ----
        filterWithIntensity(cloud);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),"Intensity filtered: %ld points", cloud->size());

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
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "ROI filtered: %ld points", filtered_cloud_->size());
 
        //体素下采样 ----
        pcl::VoxelGrid<pcl::PointXYZI> vg;
        vg.setInputCloud(filtered_cloud_);
        vg.setLeafSize(0.005f, 0.005f, 0.005f);
        vg.filter(*filtered_cloud_);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Voxel down-sampled: %ld points", filtered_cloud_->size());
 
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
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Plane inliers: %ld points", plane_cloud_->size());

#if 1
        aligned_cloud_->clear();        //旋转对齐到 Z=0
        Eigen::Vector3d normal(coeff->values[0], coeff->values[1], coeff->values[2]);

        normal.normalize();
        if (normal.z() < 0) normal = -normal;  // 保证朝向正Z

        Eigen::Vector3d z_axis(0, 0, 1);
        Eigen::Vector3d rot_axis  = normal.cross(z_axis);
        double          rot_angle = std::acos(std::clamp(normal.dot(z_axis), -1.0, 1.0));
        Eigen::Matrix3d R = Eigen::AngleAxisd(rot_angle, rot_axis.normalized()).toRotationMatrix();
        Eigen::Matrix3d R_inv = R.inverse();
 
        float avg_z = 0.0f;
        for (const auto& pt : *plane_cloud_)
        {
            Eigen::Vector3d ap = R * Eigen::Vector3d(pt.x, pt.y, pt.z);
            aligned_cloud_->push_back(pcl::PointXYZ(float(ap.x()), float(ap.y()), 0.0f));
            avg_z += float(ap.z());
        }
        avg_z /= float(plane_cloud_->size());
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Aligned cloud: %ld points, avg_z=%.4f", aligned_cloud_->size(), avg_z);
        
        float ax_min=1e9, ax_max=-1e9, ay_min=1e9, ay_max=-1e9;
        for (const auto& pt : *aligned_cloud_)
        {
            ax_min = std::min(ax_min, pt.x); ax_max = std::max(ax_max, pt.x);
            ay_min = std::min(ay_min, pt.y); ay_max = std::max(ay_max, pt.y);
        }
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Aligned XY range: X[%.4f, %.4f] Y[%.4f, %.4f]", ax_min, ax_max, ay_min, ay_max);

        //构建Occupancy Grid ----
        //分辨率取 circle_radius/5 ≈ 0.024m，保证圆孔内有足够的 free 格子
        const float grid_res = float(board_.circle_radius) / 5.0f;
        OccupancyGrid2D grid;
        grid.build(aligned_cloud_, grid_res);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Grid: %d x %d, resolution=%.4f m", grid.cols, grid.rows, grid_res);
 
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
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Expected hole area: [%d, %d] cells", area_min, area_max);
 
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
 
            RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "  Hole candidate: area=%d cells, center=(%.4f, %.4f)", area, cx, cy);
 
            if (int(hole_centers.size()) == 4) break;
        }
 
        //====验证4个圆心的几何关系 ----
        center_z0_cloud_->clear();
        if (hole_centers.size() != 4)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetector"),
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
 
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"),
                    "Geometry check: "
                    "w_top=%.4f w_bot=%.4f h_left=%.4f h_right=%.4f  [%s]",
                    w_top, w_bottom, h_left, h_right,
                    geom_ok ? "PASS" : "FAIL");
 
        if (!geom_ok)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetector"),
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
            center_cloud->push_back(pcl::PointXYZ(float(op.x()), float(op.y()), float(op.z())));
            RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "  [%s] (%.4f, %.4f, %.4f)", label[i], op.x(), op.y(), op.z());
        }
#endif

        //estimateCentersFromPlane(plane_cloud_, board_, center_cloud, 1);
        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "Detection complete: %zu / 4 circle centers", center_cloud->size());
    }

    pcl::PointCloud<pcl::PointXYZI>::Ptr getFilteredCloud()  const { return filtered_cloud_;  }
    pcl::PointCloud<pcl::PointXYZI>::Ptr getPlaneCloud()     const { return plane_cloud_;     }
    pcl::PointCloud<pcl::PointXYZ>::Ptr  getAlignedCloud()   const { return aligned_cloud_;   }
    pcl::PointCloud<pcl::PointXYZ>::Ptr  getCenterZ0Cloud()  const { return center_z0_cloud_; }
};
 

typedef std::shared_ptr<LidarDetect> LidarDetectPtr;
typedef std::shared_ptr<LidarDetector> LidarDetectorPtr;

#endif
