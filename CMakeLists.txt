cmake_minimum_required(VERSION 3.5)
project(fast_calib_multi)

# 使用ROS2的构建系统
find_package(ament_cmake REQUIRED)
# 查找ROS2核心依赖
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
# 查找PCL和OpenCV依赖
find_package(PCL REQUIRED)
find_package(OpenCV REQUIRED)

# 查找ROS2的PCL接口
find_package(pcl_conversions REQUIRED)

find_package(cv_bridge REQUIRED)
find_package(image_geometry REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_storage REQUIRED)

include_directories(
  include
  ${PCL_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)

# 设置C++标准（ROS2推荐至少C++17）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置Release模式优化标志
set(CMAKE_BUILD_TYPE Release)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
endif()

add_executable(fast_calib src/main.cpp)
# 链接依赖库
target_link_libraries(fast_calib
  ${PCL_LIBRARIES}
  ${OpenCV_LIBS}
)

ament_target_dependencies(fast_calib
  rclcpp
  sensor_msgs
  geometry_msgs
  pcl_conversions
  cv_bridge
  image_geometry
  tf2 
  tf2_geometry_msgs
  rosbag2_cpp
  rosbag2_storage
  OpenCV
  PCL
)

##test
add_executable(auto_calib src/auto_calib.cpp)
target_link_libraries(auto_calib
  ${PCL_LIBRARIES}
  ${OpenCV_LIBS}
)
ament_target_dependencies(auto_calib
  rclcpp
  sensor_msgs
  geometry_msgs
  pcl_conversions
  image_geometry
  tf2 
  tf2_geometry_msgs
  rosbag2_cpp
  rosbag2_storage
  cv_bridge
  PCL
  OpenCV
)
install(TARGETS fast_calib auto_calib
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config launch rviz_cfg
  DESTINATION share/${PROJECT_NAME}
)

ament_package()