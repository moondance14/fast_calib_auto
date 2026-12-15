from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

pkg_share = get_package_share_directory('fast_calib_multi')

def generate_launch_description():
    rviz_arg = DeclareLaunchArgument(
        'rviz', default_value='true',
        description='Whether to launch RViz'
    )

    fast_calib_node = Node(
        package='fast_calib_multi',
        executable='fast_calib',
        name='fast_calib_node',
        output='screen',
        parameters=[os.path.join(pkg_share, 'config', 'qr_params.yaml')]
    )

    circle_test_node = Node(
        package='fast_calib_multi',
        executable='circle_test',
        name='circle_test_node',
        output='screen',
        parameters=[os.path.join(pkg_share, 'config', 'params.yaml')]
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz',
        arguments=['-d', os.path.join(pkg_share, 'rviz_cfg', 'fast_livo2.rviz')],
        condition=IfCondition(LaunchConfiguration('rviz'))
    )

    return LaunchDescription([
        #rviz_arg,
        #fast_calib_node,
        circle_test_node
        #rviz_node
    ])