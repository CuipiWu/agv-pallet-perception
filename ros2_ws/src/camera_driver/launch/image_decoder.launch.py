"""在笔记本上运行：把树莓派发来的 JPEG 压缩图像解码成 raw Image 供 rviz2 显示。"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "compressed_topic",
            default_value="/camera/image_raw/compressed",
            description="CompressedImage topic published by the Pi",
        ),
        DeclareLaunchArgument(
            "output_topic",
            default_value="/camera/image_decoded",
            description="Raw Image topic for rviz2 / algorithm nodes",
        ),
        Node(
            package="camera_driver",
            executable="image_decoder_node",
            name="image_decoder_node",
            output="screen",
            parameters=[{
                "compressed_topic": LaunchConfiguration("compressed_topic"),
                "output_topic": LaunchConfiguration("output_topic"),
            }],
        ),
    ])
