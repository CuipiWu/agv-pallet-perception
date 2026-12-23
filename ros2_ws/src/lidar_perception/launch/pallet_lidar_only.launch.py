"""模式 1：纯单雷达托盘识别 Launch（官方 rplidar_ros 驱动 + 无需相机 ROI）。

启动节点:
  1. rplidar_ros/rplidar_node : 思岚官方 C++ SDK 驱动，发布高质量全量程 /scan
  2. lidar_pallet_node        : 基于 14cm-28cm-16cm-28cm-14cm（总长 100cm）模板的前方扇区三腿检测

用法示例:
  ros2 launch lidar_perception pallet_lidar_only.launch.py
  ros2 launch lidar_perception pallet_lidar_only.launch.py serial_port:=/dev/ttyUSB0 fov_half_deg:=60.0
  # 若雷达驱动已在别的终端运行，可只启检测节点:
  ros2 launch lidar_perception pallet_lidar_only.launch.py start_lidar_driver:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "start_lidar_driver",
            default_value="true",
            description="是否同时启动思岚官方 rplidar_ros 驱动节点",
        ),
        DeclareLaunchArgument(
            "serial_port",
            default_value="/dev/ttyUSB0",
            description="激光雷达串口设备路径",
        ),
        DeclareLaunchArgument(
            "scan_mode",
            default_value="Sensitivity",
            description="思岚 A1 扫描模式（Sensitivity=高灵敏度，Standard=最长积分时间，Boost=最高速）",
        ),
        DeclareLaunchArgument(
            "fov_half_deg",
            default_value="60.0",
            description="托盘检测前方有效半视场角（度，默认 ±60° 屏蔽后方与两侧；180 表示全 360°）",
        ),
        DeclareLaunchArgument(
            "max_range_m",
            default_value="12.0",
            description="雷达最大有效检测距离（m，默认拉满至 RPLIDAR A1 12m 硬件上限）",
        ),
        DeclareLaunchArgument(
            "yaw_offset_deg",
            default_value="0.0",
            description="雷达安装偏航补偿角（度）",
        ),

        # 1. 思岚官方 C++ SDK 驱动 -> /scan
        Node(
            package="rplidar_ros",
            executable="rplidar_node",
            name="rplidar_node",
            output="screen",
            condition=IfCondition(LaunchConfiguration("start_lidar_driver")),
            parameters=[{
                "channel_type": "serial",
                "serial_port": LaunchConfiguration("serial_port"),
                "serial_baudrate": 115200,
                "frame_id": "laser",
                "inverted": False,
                "angle_compensate": True,
                "scan_mode": LaunchConfiguration("scan_mode"),
            }],
        ),

        # 2. 纯单雷达无 ROI 托盘检测 -> /pallet_lidar/pose, /pallet_lidar/markers
        Node(
            package="lidar_perception",
            executable="lidar_pallet_node",
            name="lidar_pallet_node",
            output="screen",
            parameters=[{
                "scan_topic": "/scan",
                "pallet_length_m": 1.00,
                "left_leg_m": 0.14,
                "mid_leg_m": 0.16,
                "right_leg_m": 0.14,
                "fov_half_deg": LaunchConfiguration("fov_half_deg"),
                "max_range_m": LaunchConfiguration("max_range_m"),
                "yaw_offset_deg": LaunchConfiguration("yaw_offset_deg"),
            }],
        ),
    ])
