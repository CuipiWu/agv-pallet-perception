#!/usr/bin/env python3
"""双机混合（相机 + 2D 激光雷达）托盘位姿融合节点。

工作流程:
  1. 订阅 /pallet/range（相机测距位姿）-> 反算雷达系下的 ROI 搜索框；
     若相机短暂丢失，自动沿用上一帧雷达跟踪位置作为 ROI，再超时则退回全视野无 ROI 搜索；
  2. 订阅 /scan -> 在 ROI 内调用升级版 14cm-28cm-16cm-28cm-14cm（总长 100cm）三腿精测；
  3. 后端一致性融合：
     - 视觉与雷达偏差在阈值内 -> 按权重融合（默认雷达 0.85 + 相机 0.15）；
     - 偏差过大 -> 以雷达精测为准（标记 lidar_only(cam_diff)）；
     - 雷达未扫齐三条腿 -> 无缝降级到相机位姿兜底（标记 camera_fallback）；
  4. 发布融合位姿 /pallet/fused_pose 与 RViz2 可视化 /pallet/fused_markers。
"""
import json
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

from lidar_perception.lidar_pallet_node import detect_pallet


class PalletFusionNode(Node):
    def __init__(self):
        super().__init__("pallet_fusion_node")
        d = self.declare_parameter
        d("scan_topic", "/scan")
        d("cam_topic", "/pallet/range")

        # 1. 安装外参（相机在雷达正上方时 lateral 为 0）
        d("yaw_offset_deg", 0.0)
        d("offset_depth_m", 0.0)
        d("offset_lateral_m", 0.0)

        # 2. 扫描量程、前方扇区与 ROI 半宽（m）：默认拉满至 12.0m 硬件上限，远距自动按比例放宽 ROI 深度
        d("min_range_m", 0.20)
        d("max_range_m", 12.0)
        d("fov_half_deg", 60.0)
        d("roi_half_depth_m", 0.45)
        d("roi_half_lateral_m", 0.75)
        d("cam_timeout_s", 0.5)
        d("track_timeout_s", 1.5)

        # 3. 融合权重（雷达权重 0.85，相机权重 0.15）与托盘三腿几何模板（m）
        d("w_lidar", 0.85)
        d("pallet_length_m", 1.00)
        d("left_leg_m", 0.14)
        d("mid_leg_m", 0.16)
        d("right_leg_m", 0.14)

        self.cam_cache = None          # (timestamp, cam_dict)
        self.last_lidar_roi = None     # (timestamp, roi_x, roi_y)

        self.create_subscription(String, self.get_parameter("cam_topic").value, self.on_cam, 10)
        self.create_subscription(LaserScan, self.get_parameter("scan_topic").value,
                                 self.on_scan, qos_profile_sensor_data)

        self.pub_fused = self.create_publisher(String, "/pallet/fused_pose", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "/pallet/fused_markers", 10)
        self.get_logger().info("视觉+雷达托盘融合节点已启动")

    def on_cam(self, msg: String):
        data = json.loads(msg.data)
        pallets = [p for p in data.get("pallets", []) if p.get("status") != "insufficient_points"]
        if not pallets:
            return
        # 默认跟踪离得最近的那个托盘
        best_cam = min(pallets, key=lambda p: p["distance_m"])
        self.cam_cache = (time.monotonic(), best_cam)

    def _cam_to_lidar_xy(self, depth_m, lateral_m):
        """相机对齐系 (depth前, lateral右) -> 雷达原系 (x前, y左)"""
        fwd = depth_m - float(self.get_parameter("offset_depth_m").value)
        lft = -(lateral_m - float(self.get_parameter("offset_lateral_m").value))
        th = -math.radians(float(self.get_parameter("yaw_offset_deg").value))
        c, s = math.cos(th), math.sin(th)
        return fwd * c - lft * s, fwd * s + lft * c

    def _lidar_to_cam_pose(self, res):
        """雷达原系检测结果 -> 相机对齐系 (depth前, lateral右, yaw正对=0)"""
        th = math.radians(float(self.get_parameter("yaw_offset_deg").value))
        c, s = math.cos(th), math.sin(th)
        cx, cy = res["center_x_m"], res["center_y_m"]
        dx, dy = res["dx"], res["dy"]

        fwd = cx * c - cy * s
        lft = cx * s + cy * c
        d_fwd = dx * c - dy * s
        d_lft = dx * s + dy * c
        if -d_lft < 0:
            d_fwd, d_lft = -d_fwd, -d_lft

        depth = fwd + float(self.get_parameter("offset_depth_m").value)
        lateral = -lft + float(self.get_parameter("offset_lateral_m").value)
        yaw = math.degrees(math.atan2(d_fwd, -d_lft))
        return depth, lateral, yaw

    def on_scan(self, msg: LaserScan):
        now = time.monotonic()
        cam_timeout = float(self.get_parameter("cam_timeout_s").value)
        track_timeout = float(self.get_parameter("track_timeout_s").value)
        hx = float(self.get_parameter("roi_half_depth_m").value)
        hy = float(self.get_parameter("roi_half_lateral_m").value)

        # 1. 决定当前 ROI 中心
        cam_valid = self.cam_cache is not None and (now - self.cam_cache[0]) <= cam_timeout
        roi_center = None
        roi_src = "none"

        if cam_valid:
            cam = self.cam_cache[1]
            roi_center = self._cam_to_lidar_xy(cam["depth_m"], cam["lateral_m"])
            roi_src = "camera_roi"
        elif self.last_lidar_roi is not None and (now - self.last_lidar_roi[0]) <= track_timeout:
            roi_center = (self.last_lidar_roi[1], self.last_lidar_roi[2])
            roi_src = "lidar_track"

        # 2. 点云转笛卡尔坐标 + 前方扇区筛选 + 距离自适应 ROI 裁剪
        r_min = float(self.get_parameter("min_range_m").value)
        r_max = float(self.get_parameter("max_range_m").value)
        fov_rad = math.radians(float(self.get_parameter("fov_half_deg").value))
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
        ang_wrapped = (angles + math.pi) % (2.0 * math.pi) - math.pi
        valid = (
            np.isfinite(ranges)
            & (ranges >= r_min)
            & (ranges <= r_max)
            & (np.abs(ang_wrapped) <= fov_rad)
        )
        pts = np.column_stack([ranges[valid] * np.cos(angles[valid]),
                               ranges[valid] * np.sin(angles[valid])])

        hx_eff = hx
        if roi_center is not None:
            rx, ry = roi_center
            # 远距离单目深度误差随距离增大，按 18% 深度自适应放宽 ROI 纵向半宽，避免把托盘切出 ROI
            hx_eff = max(hx, 0.18 * math.hypot(rx, ry))
            mask = (np.abs(pts[:, 0] - rx) <= hx_eff) & (np.abs(pts[:, 1] - ry) <= hy)
            pts_roi = pts[mask]
        else:
            pts_roi = pts

        # 3. 在 ROI（或全视野）内跑 14-16-14 / 100cm 距离自适应雷达三腿精测
        l_res = detect_pallet(
            pts_roi,
            pallet_len=float(self.get_parameter("pallet_length_m").value),
            left_leg_m=float(self.get_parameter("left_leg_m").value),
            mid_leg_m=float(self.get_parameter("mid_leg_m").value),
            right_leg_m=float(self.get_parameter("right_leg_m").value),
            angle_step_rad=abs(float(msg.angle_increment)) if msg.angle_increment else math.radians(0.5),
        )

        # 4. 后端位姿融合与兜底
        out = None
        if l_res is not None:
            self.last_lidar_roi = (now, l_res["center_x_m"], l_res["center_y_m"])
            lz, lx, lyaw = self._lidar_to_cam_pose(l_res)

            if cam_valid:
                cam = self.cam_cache[1]
                cz, cx_cam, cyaw = cam["depth_m"], cam["lateral_m"], cam["yaw_deg"]
                # 一致性校验：近距 ±0.25m、远距按 15% 深度放宽，偏差合理则加权融合，否则以雷达精测为准
                z_tol = max(0.25, 0.15 * abs(lz))
                if abs(lz - cz) < z_tol and abs(lyaw - cyaw) < 10.0:
                    w = float(self.get_parameter("w_lidar").value)
                    z = w * lz + (1.0 - w) * cz
                    x = w * lx + (1.0 - w) * cx_cam
                    yaw = w * lyaw + (1.0 - w) * cyaw
                    src = "fused_lidar_cam"
                else:
                    z, x, yaw, src = lz, lx, lyaw, "lidar_only(cam_diff)"
            else:
                z, x, yaw, src = lz, lx, lyaw, "lidar_track_only"

            out = {
                "stamp": f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}",
                "source": src,
                "roi_mode": roi_src,
                "distance_m": round(math.hypot(z, x), 4),
                "depth_m": round(z, 4),
                "lateral_m": round(x, 4),
                "bearing_deg": round(math.degrees(math.atan2(x, z)), 2),
                "yaw_deg": round(yaw, 2),
                "measured_len_m": round(l_res["measured_len_m"], 3),
                "leg_widths_m": l_res["leg_widths_m"],
                "lidar_rms_cm": l_res["line_rms_cm"],
            }
        elif cam_valid:
            # 雷达没扫到完整三条腿时，无缝降级到相机 3-DoF 位姿兜底
            cam = self.cam_cache[1]
            out = {
                "source": "camera_fallback",
                "roi_mode": roi_src,
                "distance_m": round(cam["distance_m"], 4),
                "depth_m": round(cam["depth_m"], 4),
                "lateral_m": round(cam["lateral_m"], 4),
                "bearing_deg": round(cam["bearing_deg"], 2),
                "yaw_deg": round(cam["yaw_deg"], 2),
            }

        if out is not None:
            s = String()
            s.data = json.dumps(out, ensure_ascii=False)
            self.pub_fused.publish(s)

        self.publish_markers(msg.header, roi_center, hx_eff, hy, l_res)

    def publish_markers(self, header, roi_center, hx, hy, l_res):
        ma = MarkerArray()
        # 1. 青色 ROI 矩形框
        m_roi = Marker(header=header, ns="fusion", id=10, type=Marker.LINE_STRIP)
        if roi_center is not None:
            m_roi.action = Marker.ADD
            m_roi.scale.x = 0.015
            m_roi.color.g, m_roi.color.b, m_roi.color.a = 1.0, 1.0, 0.9
            rx, ry = roi_center
            corners = [(rx - hx, ry - hy), (rx + hx, ry - hy),
                       (rx + hx, ry + hy), (rx - hx, ry + hy), (rx - hx, ry - hy)]
            m_roi.points = [Point(x=float(px), y=float(py), z=0.05) for px, py in corners]
        else:
            m_roi.action = Marker.DELETE
        ma.markers.append(m_roi)

        # 2. 黄色拟合托盘边 + 红色中心点
        m_line = Marker(header=header, ns="fusion", id=11, type=Marker.LINE_STRIP)
        m_c = Marker(header=header, ns="fusion", id=12, type=Marker.SPHERE)
        if l_res is not None:
            m_line.action = Marker.ADD
            m_line.scale.x = 0.02
            m_line.color.r, m_line.color.g, m_line.color.a = 1.0, 1.0, 1.0
            pl, pr = l_res["p_left"], l_res["p_right"]
            m_line.points = [Point(x=float(pl[0]), y=float(pl[1]), z=0.04),
                             Point(x=float(pr[0]), y=float(pr[1]), z=0.04)]

            m_c.action = Marker.ADD
            m_c.pose.position = Point(x=l_res["center_x_m"], y=l_res["center_y_m"], z=0.05)
            m_c.scale.x = m_c.scale.y = m_c.scale.z = 0.06
            m_c.color.r, m_c.color.a = 1.0, 1.0
        else:
            m_line.action = Marker.DELETE
            m_c.action = Marker.DELETE
        ma.markers.extend([m_line, m_c])
        self.pub_mk.publish(ma)


def main():
    rclpy.init()
    node = PalletFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()