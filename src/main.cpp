#include "qr_detect.hpp"
#include "lidar_detect.hpp"
#include "data_preprocess.hpp"

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("mono_qr_pattern");

    Params params = loadParameters(node);
    if (params.samples.empty())
    {
        RCLCPP_ERROR(node->get_logger(), "No effective samples,Quit...");
        rclcpp::shutdown();
        return -1;
    }

    cv::Mat K = (cv::Mat_<float>(3,3)
        << params.fx, 0, params.cx,
        0, params.fy, params.cy,
        0, 0, 1);
    cv::Mat D = (cv::Mat_<float>(1,5)
        << params.k1, params.k2, params.p1, params.p2, 0);

    pcl::PointCloud<pcl::PointXYZ>::Ptr all_lidar_centers(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr all_qr_centers(new pcl::PointCloud<pcl::PointXYZ>);

    std::vector<SampleResult> results;

    QRDetectPtr qrDetectPtr = std::make_shared<QRDetect>(node, params);
    //sample calib
    for (int si = 0; si < (int)params.samples.size(); si++)
    {
        const SampleParams& sp = params.samples[si];
        SampleResult res;
        res.idx = si;
        res.ok  = false;
        res.cloud.reset(new pcl::PointCloud<pcl::PointXYZI>);
        res.lidar_centers.reset(new pcl::PointCloud<pcl::PointXYZ>);
        res.qr_centers.reset(new pcl::PointCloud<pcl::PointXYZ>);
        DataPreprocess dp(sp);
        if (dp.img_input_.empty() || dp.cloud_input_->empty())
        {
            RCLCPP_WARN(rclcpp::get_logger("SampleParameter"), "Sample[%d] read failed,skipped...", si);
            results.push_back(res);
            continue;
        }
        res.img = dp.img_input_.clone();
        pcl::copyPointCloud(*dp.cloud_input_, *res.cloud);

        pcl::PointCloud<pcl::PointXYZ>::Ptr qr_raw(new pcl::PointCloud<pcl::PointXYZ>);
        qrDetectPtr->detect_qr(dp.img_input_, qr_raw);
        if (qr_raw->size() != 4)
        {
            RCLCPP_WARN(rclcpp::get_logger("MonoQRDetector"), "Sample[%d] QRDetect %zu circles(expect 4),skipped...", si, qr_raw->size());
            results.push_back(res);
            continue;
        }
        //相机端（Y轴朝下，"上"是-Y方向）
        Eigen::Vector3f world_up_camera(0, -1, 0);
        //sortCentersByPCA(qr_raw, res.qr_centers, world_up_camera);
        sortCenters(qr_raw, res.qr_centers, world_up_camera);

        LidarDetector lidarDetect(node, params, sp);
        pcl::PointCloud<pcl::PointXYZ>::Ptr lidar_raw(new pcl::PointCloud<pcl::PointXYZ>);
        lidarDetect.detect_lidar(dp.cloud_input_, lidar_raw);
        if (lidar_raw->size() != 4)
        {
            RCLCPP_WARN(rclcpp::get_logger("LidarDetector"), "Sample[%d] LidarDetect %zu circles(expect 4),skipped...", si, lidar_raw->size());
            results.push_back(res);
            continue;
        }
        //雷达端（"上"是Z方向）
        Eigen::Vector3f world_up_lidar(0, 0, 1);
        //sortCentersByPCA(lidar_raw, res.lidar_centers, world_up_lidar);
        sortCenters(lidar_raw, res.lidar_centers, world_up_lidar, 1); //1左侧安装，-1右侧安装

        RCLCPP_INFO(rclcpp::get_logger("MonoQRDetector"), "*********************Sample[%d] qr_centers:*********************", si);
        for (size_t i = 0; i < res.qr_centers->size(); i++)
        {
            auto& p = res.qr_centers->points[i];
            RCLCPP_INFO(rclcpp::get_logger("MonoQRDetector"), "    [%ld] %f, %f, %f", i, p.x, p.y, p.z);
        }

        RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "*********************Sample[%d] lidar_centers:*********************", si);
        for (size_t i = 0; i < res.lidar_centers->size(); i++)
        {
            auto& p = res.lidar_centers->points[i];
            RCLCPP_INFO(rclcpp::get_logger("LidarDetector"), "    [%ld] %f, %f, %f", i, p.x, p.y, p.z);
        }

        //single svd
        Eigen::Matrix4f sample_transformation;
        pcl::registration::TransformationEstimationSVD<pcl::PointXYZ, pcl::PointXYZ> sample_svd;
        sample_svd.estimateRigidTransformation(*res.lidar_centers, *res.qr_centers, sample_transformation);
        RCLCPP_INFO(rclcpp::get_logger("SampleCalib"), "Sample[%d] T_cam_lidar:", si);
        RCLCPP_INFO(rclcpp::get_logger("SampleCalib"), "    %f %f %f %f", sample_transformation(0,0), sample_transformation(0,1), sample_transformation(0,2), sample_transformation(0,3));
        RCLCPP_INFO(rclcpp::get_logger("SampleCalib"), "    %f %f %f %f", sample_transformation(1,0), sample_transformation(1,1), sample_transformation(1,2), sample_transformation(1,3));
        RCLCPP_INFO(rclcpp::get_logger("SampleCalib"), "    %f %f %f %f", sample_transformation(2,0), sample_transformation(2,1), sample_transformation(2,2), sample_transformation(2,3));
        RCLCPP_INFO(rclcpp::get_logger("SampleCalib"), "    %f %f %f %f", sample_transformation(3,0), sample_transformation(3,1), sample_transformation(3,2), sample_transformation(3,3));
        pcl::PointCloud<pcl::PointXYZ>::Ptr aligned_sample(new pcl::PointCloud<pcl::PointXYZ>);
        alignPointCloud(res.lidar_centers, aligned_sample, sample_transformation);
        double sample_3d_rmse = computeRMSE(res.qr_centers, aligned_sample);
        RCLCPP_INFO(rclcpp::get_logger("SampleCalib"), "Sample[%d] 3D RMSE: %f", si, sample_3d_rmse);
        float sample_pixel_rmse = computeReprojRMSE(res.lidar_centers, res.qr_centers, sample_transformation, K, D, false);
        RCLCPP_INFO(rclcpp::get_logger("SampleCalib"), "Sample[%d] reprojection pixel RMSE: %f", si, sample_pixel_rmse);
        //save sample calib result
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored(new pcl::PointCloud<pcl::PointXYZRGB>);
        projectPointCloudToImage(dp.cloud_input_, sample_transformation, K, D, dp.img_input_, colored);
        saveCalibrationResults(params, sample_transformation, colored, qrDetectPtr->imageCopy_, std::to_string(si));
        // pcl::io::savePCDFileASCII(params.output_path + "/filtered_" + std::to_string(si) + ".pcd", *lidarDetect.getFilteredCloud());
        // pcl::io::savePCDFileASCII(params.output_path + "/aligned_" + std::to_string(si) + ".pcd", *lidarDetect.getAlignedCloud());
        // pcl::io::savePCDFileASCII(params.output_path + "/plane_" + std::to_string(si) + ".pcd", *lidarDetect.getPlaneCloud());
        // pcl::io::savePCDFileASCII(params.output_path + "/z0_" + std::to_string(si) + ".pcd", *lidarDetect.getCenterZ0Cloud());
        *all_qr_centers    += *res.qr_centers;
        *all_lidar_centers += *res.lidar_centers;
        res.ok = true;
        results.push_back(res);
    }

    int valid_cnt = 0;
    for (auto& r : results) if (r.ok) valid_cnt++;
    if (valid_cnt == 0)
    {
        RCLCPP_ERROR(rclcpp::get_logger("CalibCheck"), "all samples detect failed,calibration can not work...");
        rclcpp::shutdown();
        return -1;
    }

    RCLCPP_INFO(rclcpp::get_logger("CalibCheck"), "Effective samples check: %d / %ld", valid_cnt, params.samples.size());
    RCLCPP_INFO(rclcpp::get_logger("CalibCheck"), "Total circles:lidar=%ld, qr=%ld", all_lidar_centers->size(), all_qr_centers->size());

    //global SVD
    Eigen::Matrix4f transformation;
    pcl::registration::TransformationEstimationSVD<pcl::PointXYZ, pcl::PointXYZ> svd;
    svd.estimateRigidTransformation(*all_lidar_centers, *all_qr_centers, transformation);
    RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "Global T_cam_lidar:");
    RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "    %f %f %f %f", transformation(0,0), transformation(0,1), transformation(0,2), transformation(0,3));
    RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "    %f %f %f %f", transformation(1,0), transformation(1,1), transformation(1,2), transformation(1,3));
    RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "    %f %f %f %f", transformation(2,0), transformation(2,1), transformation(2,2), transformation(2,3));
    RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "    %f %f %f %f", transformation(3,0), transformation(3,1), transformation(3,2), transformation(3,3));
    pcl::PointCloud<pcl::PointXYZ>::Ptr aligned_all(new pcl::PointCloud<pcl::PointXYZ>);
    alignPointCloud(all_lidar_centers, aligned_all, transformation);
    double global_3d_rmse = computeRMSE(all_qr_centers, aligned_all);
    RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "Global 3D RMSE: %f", global_3d_rmse);
    //global reprojection rsme
    float global_reproj = computeReprojRMSE(all_lidar_centers, all_qr_centers, transformation, K, D, false);
    RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "Global reprojection pixel RMSE: %f", global_reproj);

    //sample reprojection
    RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "Samples reprojection err:");
    std::vector<float> sample_rmses;
    for (auto& res : results)
    {
        if (!res.ok)
        {
            RCLCPP_WARN(rclcpp::get_logger("GlobalCalib"), "Samples[%d] detect failed, skipped...", res.idx);
            continue;
        }
        float rmse = computeReprojRMSE(res.lidar_centers, res.qr_centers, transformation, K, D, true, res.idx);
        sample_rmses.push_back(rmse);
        RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "Samples[%d] reprojection pixel RMSE: %f", res.idx, rmse);
        //SAVE global calib result on sample
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored(new pcl::PointCloud<pcl::PointXYZRGB>);
        projectPointCloudToImage(res.cloud, transformation, K, D, res.img, colored);
        saveCalibrationResults(params, transformation, colored, res.img, "multi_sample_"+std::to_string(res.idx));
    }
    //stderror
    if (sample_rmses.size() > 1)
    {
        float mean = std::accumulate(sample_rmses.begin(), sample_rmses.end(), 0.f) / sample_rmses.size();
        float var = 0;
        for (float v : sample_rmses) var += (v-mean)*(v-mean);
        var /= sample_rmses.size();
        RCLCPP_INFO(rclcpp::get_logger("GlobalCalib"), "Global mean-err:%fpx, std-err:%fpx", mean, std::sqrt(var));
    }

    //debug publish
    auto colored_pub = node->create_publisher<sensor_msgs::msg::PointCloud2>("colored_cloud", 1);

    rclcpp::Rate rate(1);
    while (rclcpp::ok())
    {
        if (DEBUG)
        {
            sensor_msgs::msg::PointCloud2 lidar_msg, qr_msg;
            pcl::toROSMsg(*all_lidar_centers, lidar_msg);
            pcl::toROSMsg(*all_qr_centers,    qr_msg);
            lidar_msg.header.stamp = node->now();
            lidar_msg.header.frame_id = "map";
            qr_msg.header = lidar_msg.header;
            qrDetectPtr->qr_pub_->publish(qr_msg);
        }
        rclcpp::spin_some(node);
        rate.sleep();
    }

    rclcpp::shutdown();
    return 0;
}
