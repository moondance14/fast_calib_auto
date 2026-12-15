#include <iostream>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <rclcpp/rclcpp.hpp>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <message_filters/sync_policies/approximate_time.h>


using namespace message_filters;


class CalibCheckNode : public rclcpp::Node {
private:
    message_filters::Subscriber<sensor_msgs::msg::PointCloud2>      pcd_sub_;
    message_filters::Subscriber<sensor_msgs::msg::CompressedImage>  img_sub_;
    using ApproximateSyncPolicy = message_filters::sync_policies::ApproximateTime<
                                    sensor_msgs::msg::PointCloud2, sensor_msgs::msg::CompressedImage>;
    using ApproximateSynchronizer = message_filters::Synchronizer<ApproximateSyncPolicy>;
    std::shared_ptr<ApproximateSynchronizer>                        approximate_sync_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr     result_pub_;
    cv::Mat K = (cv::Mat_<float>(3, 3) << 1043.027766, 0,           940.218485,
                                          0,           1044.010497, 503.313322,
                                          0,           0,           1);
    cv::Mat D = (cv::Mat_<float>(1, 5) << -0.310556, 0.068079, 0.002681, 0.000702, 0);

    Eigen::Matrix4f T = Eigen::Matrix4f::Zero();;

public:
    CalibCheckNode() : Node("calib_recheck_node")
    {
        this->pcd_sub_.subscribe(this, "/pointcloud_left");
        this->img_sub_.subscribe(this, "/video9/image_compressed");
        // T << 0.997017, 0.061570,  -0.046548, -0.221797,
        //     -0.021143, -0.362134, -0.931886, 0.417344,
        //     -0.074233, 0.930090,  -0.359752, 0.272790,
        //     0.0,       0.0,       0.0,       1.0;
        T << 0.999391,   0.031627,  -0.014747, -0.017456,
            -0.004188,  -0.310830,  -0.950456, 0.093004,
            -0.034644,   0.949939,  -0.310508, 0.110365,
            0.0,         0.0,       0.0,       1.0;
        approximate_sync_ = std::make_shared<ApproximateSynchronizer>(ApproximateSyncPolicy(4), this->pcd_sub_, this->img_sub_);
        approximate_sync_->setAgePenalty(0.01);
        approximate_sync_->registerCallback(std::bind(&CalibCheckNode::SyncCallback, this, std::placeholders::_1, std::placeholders::_2));
        result_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/projection_cloud",   1);
        RCLCPP_INFO(this->get_logger(), "Sync Node start.");
    }

private:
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

    void SyncCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& pcl_msg, const sensor_msgs::msg::CompressedImage::ConstSharedPtr& img_msg)
    {
        RCLCPP_INFO(this->get_logger(), "pointcloud topic and compressed image topic sync successful.");
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr out(new pcl::PointCloud<pcl::PointXYZRGB>);
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>);
        pcl::fromROSMsg(*pcl_msg, *cloud);
        cv::Mat image;
        try
        {
            image = cv_bridge::toCvCopy(img_msg, "bgr8")->image;
        }
        catch(const std::exception& e)
        {
            std::cerr << e.what() << '\n';
        }
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
        projectPointCloudToImage(cloud, this->T, this->K, this->D, image, out);

        sensor_msgs::msg::PointCloud2 msg;
        pcl::toROSMsg(*out, msg);
        msg.header = std_msgs::msg::Header();
        msg.header.stamp = this->now();
        this->result_pub_->publish(msg);        
    }

};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    auto node = std::make_shared<CalibCheckNode>();
    
    rclcpp::spin(node);
    rclcpp::shutdown();
    
    return 0;
}
