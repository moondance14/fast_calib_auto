from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

pkg_share = get_package_share_directory('fast_calib_multi')

def generate_launch_description():
    calib_node = Node(
        package='fast_calib_multi',
        executable='auto_calib',
        name='calib_node',
        output='screen',
        parameters=[os.path.join(pkg_share, 'config', 'bag_params.yaml')]
    )


    return LaunchDescription([
        calib_node
    ])