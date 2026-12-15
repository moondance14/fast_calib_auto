#ifndef DATA_PREPROCESS_HPP
#define DATA_PREPROCESS_HPP

#include <Eigen/Core>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/common/impl/io.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>
#include <rosbag2_cpp/readers/sequential_reader.hpp>
#include <rosbag2_storage/storage_options.hpp>
#include <rosbag2_cpp/converter_options.hpp>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>

using namespace std;
using namespace cv;
namespace r2s   = rosbag2_storage;
namespace r2cpp = rosbag2_cpp;


class DataPreprocess
{
public:
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_input_;
    cv::Mat img_input_;
    DataPreprocess(const SampleParams& sp) : cloud_input_(new pcl::PointCloud<pcl::PointXYZI>)
    {
        //image parse
        img_input_ = cv::imread(sp.image_path, cv::IMREAD_UNCHANGED);
        if (img_input_.channels() == 4)
        cv::cvtColor(img_input_, img_input_, cv::COLOR_BGRA2BGR);
        if (img_input_.empty())
        {
            RCLCPP_ERROR(rclcpp::get_logger("DataPreprocess"), "read image failed:%s", sp.image_path.c_str());
            return;
        }
        
        if(sp.bag_path.find(".pcd") != std::string::npos)
        {
            //pcd file
            if (pcl::io::loadPCDFile<pcl::PointXYZI>(sp.bag_path, *cloud_input_) == -1)
            {
                PCL_ERROR("无法读取 PCD 文件\n");
            }
        }
        else
        {
            //bag file
            r2cpp::readers::SequentialReader reader;
            r2s::StorageOptions   storage_opt;
            r2cpp::ConverterOptions conv_opt;
            storage_opt.uri                         = sp.bag_path;
            storage_opt.storage_id                  = "mcap";
            conv_opt.input_serialization_format     = "cdr";
            conv_opt.output_serialization_format    = "cdr";
            try {
                reader.open(storage_opt, conv_opt);
            } catch (const std::exception& e) {
                RCLCPP_ERROR(rclcpp::get_logger("DataPreprocess"), "can not open rosbag:%s", e.what());
                return;
            }
            rclcpp::Serialization<sensor_msgs::msg::PointCloud2> serializer;
            int frames = 0;
            while (reader.has_next())
            {
                auto bag_msg = reader.read_next();
                if (bag_msg->topic_name != sp.lidar_topic) continue;
                rclcpp::SerializedMessage smsg(*bag_msg->serialized_data);
                auto pcl2 = std::make_shared<sensor_msgs::msg::PointCloud2>();
                try {
                    serializer.deserialize_message(&smsg, pcl2.get());
                    pcl::PointCloud<pcl::PointXYZI> tmp;
                    pcl::fromROSMsg(*pcl2, tmp);
                    *cloud_input_ += tmp;
                    frames++;
                    if(frames >= 200) break;    //设置一个最大读取帧数，录太多帧全部加载没什么价值，反而增加边缘噪点
                } catch (...) {
                    RCLCPP_WARN(rclcpp::get_logger("DataPreprocess"), "PointCloud2 parse failed,skip this frame...");
                }
            }
        }

        RCLCPP_INFO(rclcpp::get_logger("DataPreprocess"), "Sample: %s,points number: %ld", sp.image_path.c_str(), cloud_input_->size());
    }
};

typedef std::shared_ptr<DataPreprocess> DataPreprocessPtr;

#endif
