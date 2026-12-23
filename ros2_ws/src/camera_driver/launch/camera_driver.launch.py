"""Pure camera driver launch (no object detection / no YOLO)."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# 相对本文件定位仓库根目录的 config/（不依赖当前工作目录）
CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "camera_index",
            default_value="2",
            description="USB camera index, e.g. /dev/video2 -> 2",
        ),
        DeclareLaunchArgument(
            "publish_hz",
            default_value="30.0",
            description="Image publish frequency in Hz",
        ),
        DeclareLaunchArgument(
            "frame_id",
            default_value="camera_optical_frame",
            description="frame_id written to Image.header",
        ),
        DeclareLaunchArgument(
            "camera_info_url",
            default_value="file://" + str(CONFIG_DIR / "ost.yaml"),
            description="ROS camera_info YAML used for undistortion",
        ),
        DeclareLaunchArgument(
            "rectify",
            default_value="true",
            description="Undistort the published image using the calibration file (can be combined with compression)",
        ),
        DeclareLaunchArgument(
            "use_compressed",
            default_value="true",
            description="Publish JPEG CompressedImage to /camera/image_raw/compressed (saves bandwidth)",
        ),
        DeclareLaunchArgument(
            "jpeg_quality",
            default_value="40",
            description="JPEG quality 1-100, lower = smaller bandwidth",
        ),
        Node(
            package="camera_driver",
            executable="camera_publisher_node",
            name="camera_driver_node",
            output="screen",
            parameters=[{
                "camera_index": LaunchConfiguration("camera_index"),
                "publish_hz": LaunchConfiguration("publish_hz"),
                "frame_id": LaunchConfiguration("frame_id"),
                "camera_info_url": LaunchConfiguration("camera_info_url"),
                "rectify": LaunchConfiguration("rectify"),
                "use_compressed": LaunchConfiguration("use_compressed"),
                "jpeg_quality": LaunchConfiguration("jpeg_quality"),
            }],
        ),
    ])
