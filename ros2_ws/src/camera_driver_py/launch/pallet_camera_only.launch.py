"""模式 2：纯单相机托盘识别与测距 Launch。

启动节点:
  1. camera_pallet_node : USB 相机采集 + 去畸变 + YOLO 12 关键点检测
  2. pallet_range_node  : 单目位姿解算（默认 6-DoF PnP，俯仰角变化也准确；
                          传入 use_floor_3dof:=true 可启用地面 3-DoF 并自带失效自动回退）

托盘实测尺寸已对齐:
  总长 100cm = 左腿 14cm + 左孔 28cm + 中腿 16cm + 右孔 28cm + 右腿 14cm

用法示例:
  ros2 launch camera_driver_py pallet_camera_only.launch.py
  ros2 launch camera_driver_py pallet_camera_only.launch.py camera_index:=2 use_floor_3dof:=false
  # 若相机节点已在别的终端运行，可只启测距节点:
  ros2 launch camera_driver_py pallet_camera_only.launch.py start_camera:=false
"""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# 相对本文件定位仓库根目录的 config/（不依赖当前工作目录）
CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "start_camera",
            default_value="true",
            description="是否同时启动相机采集与 YOLO 检测节点",
        ),
        DeclareLaunchArgument(
            "camera_index",
            default_value="2",
            description="USB 摄像头索引号（如 /dev/video2 -> 2）",
        ),
        DeclareLaunchArgument(
            "use_floor_3dof",
            default_value="false",
            description="是否启用地面 3-DoF（俯仰角变动未重标定时建议保持 false 走纯 6-DoF）",
        ),
        DeclareLaunchArgument(
            "floor_calib",
            default_value=str(CONFIG_DIR / "floor_calib.json"),
            description="地面标定文件路径",
        ),

        # 1. 相机采集 + 去畸变 + YOLO 关键点检测 -> /pallet/detections, /camera/image_annotated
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

        # 2. 单目托盘测距 -> /pallet/range, /camera/image_range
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
                "floor_calib": LaunchConfiguration("floor_calib"),
            }],
        ),
    ])
