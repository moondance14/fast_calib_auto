#ifndef _DATA_PREPROCESS_H_
#define _DATA_PREPROCESS_H_

#include <Eigen/Core>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/common/impl/io.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <rosbag2_cpp/converter_options.hpp>
#include <rosbag2_storage/storage_options.hpp>
#include <rosbag2_cpp/readers/sequential_reader.hpp>

#include "utils.h"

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
                PCL_ERROR("can not open pcd file,please check file path.\n");
            }
        }
        else
        {
            //bag file
            r2cpp::readers::SequentialReader    reader;
            r2s::StorageOptions                 storage_opt;
            r2cpp::ConverterOptions             conv_opt;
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
            //如果是bag包，设定一个最大合并帧数，录制帧数过多时全部录入没有太大价值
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
                    if(frames >= MAX_FRAMES) break;
                } catch (...) {
                    RCLCPP_WARN(rclcpp::get_logger("DataPreprocess"), "PointCloud2 parse failed,skip this frame...");
                }
            }
        }

        RCLCPP_INFO(rclcpp::get_logger("DataPreprocess"), "Sample: %s,points number: %ld", sp.image_path.c_str(), cloud_input_->size());
    }
};

class BagPreprocessor
{
public:
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_input_;
    cv::Mat img_input_;

    BagPreprocessor(const SampleParams& sp) : cloud_input_(new pcl::PointCloud<pcl::PointXYZI>)
    {
        if(!sp.image_path.empty())
        {
            img_input_ = cv::imread(sp.image_path, cv::IMREAD_UNCHANGED);
            if (img_input_.channels() == 4)
                cv::cvtColor(img_input_, img_input_, cv::COLOR_BGRA2BGR);
        }
        else
        {
            RCLCPP_INFO(rclcpp::get_logger("DataPreprocess"), "image path is empty,try to read from ros2bag.");
        }

        if(sp.bag_path.find(".pcd") != std::string::npos)
        {
            if (pcl::io::loadPCDFile<pcl::PointXYZI>(sp.bag_path, *cloud_input_) == -1)
            {
                PCL_ERROR("can not open pcd file,please check file path.\n");
            }
        }
        else
        {
            r2cpp::readers::SequentialReader    reader;
            r2s::StorageOptions                 storage_opt;
            r2cpp::ConverterOptions             conv_opt;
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

            rclcpp::Serialization<sensor_msgs::msg::PointCloud2>     pcd_serializer;
            rclcpp::Serialization<sensor_msgs::msg::CompressedImage> img_serializer;
            int pcd_frames = 0;
            int img_count  = 0;
            while(reader.has_next())
            {
                auto bag_msg = reader.read_next();
                if(bag_msg->topic_name == sp.lidar_topic && pcd_frames < MAX_FRAMES)
                {
                    rclcpp::SerializedMessage smsg(*bag_msg->serialized_data);
                    auto pcl2 = std::make_shared<sensor_msgs::msg::PointCloud2>();
                    try {
                        pcd_serializer.deserialize_message(&smsg, pcl2.get());
                        pcl::PointCloud<pcl::PointXYZI> tmp;
                        pcl::fromROSMsg(*pcl2, tmp);
                        *cloud_input_ += tmp;
                        pcd_frames++;
                    } catch (...) {
                        RCLCPP_WARN(rclcpp::get_logger("DataPreprocess"), "PointCloud2 parse failed, skip.");
                    }
                    continue;
                }
                if (bag_msg->topic_name == sp.image_topic)
                {
                    img_count++;
                    if (img_count != MAX_FRAMES) continue;
                    rclcpp::SerializedMessage smsg(*bag_msg->serialized_data);
                    auto img = std::make_shared<sensor_msgs::msg::CompressedImage>();
                    try {
                        img_serializer.deserialize_message(&smsg, img.get());
                        cv::Mat buf(1, int(img->data.size()), CV_8UC1, const_cast<uint8_t*>(img->data.data()));
                        cv::Mat ret = cv::imdecode(buf, cv::IMREAD_COLOR);
                        if (!ret.empty())
                        {
                            img_input_ = ret;
                        }
                    } catch (...) {
                        RCLCPP_WARN(rclcpp::get_logger("DataPreprocess"), "Image parse failed, skip.");
                    }
                }
            }
        }
   
        RCLCPP_INFO(rclcpp::get_logger("DataPreprocess"), "Sample: %s,points number: %ld", sp.bag_path.c_str(), cloud_input_->size());
        RCLCPP_INFO(rclcpp::get_logger("DataPreprocess"), "Image: width--%d, height--%d", img_input_.cols, img_input_.rows);
    }
};

typedef std::shared_ptr<DataPreprocess> DataPreprocessPtr;

#endif