"""模式 3：双机混合（相机 + 思岚官方 rplidar_ros 2D 激光雷达）托盘融合识别 Launch。

启动节点:
  1. rplidar_ros/rplidar_node : 思岚官方 C++ SDK 驱动 -> /scan
  2. camera_pallet_node       : USB 相机采集 + YOLO 12 点检测 -> /pallet/detections
  3. pallet_range_node        : 单目测距（默认 6-DoF，抗俯仰变化）-> /pallet/range
  4. pallet_fusion_node       : 视觉 ROI 引导 + 14-16-14 雷达三腿精测 + 双向融合兜底 -> /pallet/fused_pose

用法示例:
  ros2 launch lidar_perception pallet_fusion.launch.py
  ros2 launch lidar_perception pallet_fusion.launch.py serial_port:=/dev/ttyUSB0 camera_index:=2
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
            "start_camera",
            default_value="true",
            description="是否同时启动相机采集与 YOLO 检测节点",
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
            "camera_index",
            default_value="2",
            description="USB 摄像头索引号",
        ),
        DeclareLaunchArgument(
            "use_floor_3dof",
            default_value="false",
            description="相机测距节点是否启用地面 3-DoF（未重标定时建议保持 false）",
        ),
        DeclareLaunchArgument(
            "yaw_offset_deg",
            default_value="0.0",
            description="雷达相对相机的安装偏航角补偿（度）",
        ),
        DeclareLaunchArgument(
            "offset_depth_m",
            default_value="0.0",
            description="雷达相对相机的前后安装偏移（m）",
        ),
        DeclareLaunchArgument(
            "offset_lateral_m",
            default_value="0.0",
            description="雷达相对相机的左右安装偏移（m）",
        ),
        DeclareLaunchArgument(
            "w_lidar",
            default_value="0.85",
            description="融合时激光雷达权重（0~1，默认 0.85）",
        ),
        DeclareLaunchArgument(
            "max_range_m",
            default_value="12.0",
            description="雷达最大有效检测距离（m，默认拉满至 12m 硬件上限）",
        ),
        DeclareLaunchArgument(
            "fov_half_deg",
            default_value="60.0",
            description="雷达前方有效半视场角（度，默认 ±60° 在驱动层屏蔽其余方向；180 表示全 360°）",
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

        # 2. 相机采集 + YOLO 关键点检测 -> /pallet/detections
        Node(
            package="camera_driver_py",
            executable="camera_pallet_node",
            name="pallet_camera_node",
            output="screen",
            condition=IfCondition(LaunchConfiguration("start_camera")),
            parameters=[{
                "camera_index": LaunchConfiguration("camera_index"),
            }],
        ),

        # 3. 相机单目测距 -> /pallet/range
        Node(
            package="camera_driver_py",
            executable="pallet_range_node",
            name="pallet_range_node",
            output="screen",
            parameters=[{
                "pallet_length_cm": 100.0,
                "pallet_height_cm": 13.0,
                "hole_length_cm": 28.0,
                "hole_height_cm": 10.0,
                "hole_margin_cm": 14.0,
                "use_floor_3dof": LaunchConfiguration("use_floor_3dof"),
            }],
        ),

        # 4. 视觉 + 雷达融合节点 -> /pallet/fused_pose, /pallet/fused_markers
        Node(
            package="lidar_perception",
            executable="pallet_fusion_node",
            name="pallet_fusion_node",
            output="screen",
            parameters=[{
                "scan_topic": "/scan",
                "cam_topic": "/pallet/range",
                "pallet_length_m": 1.00,
                "left_leg_m": 0.14,
                "mid_leg_m": 0.16,
                "right_leg_m": 0.14,
                "yaw_offset_deg": LaunchConfiguration("yaw_offset_deg"),
                "offset_depth_m": LaunchConfiguration("offset_depth_m"),
                "offset_lateral_m": LaunchConfiguration("offset_lateral_m"),
                "w_lidar": LaunchConfiguration("w_lidar"),
                "max_range_m": LaunchConfiguration("max_range_m"),
                "fov_half_deg": LaunchConfiguration("fov_half_deg"),
            }],
        ),
    ])
