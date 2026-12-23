#!/usr/bin/env python3
"""2D 激光雷达纯单目(单雷达)托盘位姿检测节点 — 无需相机 ROI 全视野精确识别版。

物理模型（托盘正面 3 条底边支架，总长 100 cm）:
  左腿 14 cm  |  左叉孔 28 cm  |  中腿 16 cm  |  右叉孔 28 cm  |  右腿 14 cm
  |<--0.14-->|   |<--0.28-->|   |<--0.16-->|   |<--0.28-->|   |<--0.14-->|
  |<------------------------------ 1.00 m ------------------------------>|
  相邻腿中心距: 左-中 = 0.43 m, 中-右 = 0.43 m（对圆弧边缘剔除不敏感）

核心算法流程（无需任何视觉 ROI）:
  1. 1D 有序点云按相邻欧氏距离聚类，并自动合并 0°/360° 跨零缝簇（防止正前方中腿被劈成两半）；
  2. 结合 14cm/16cm/14cm 单腿弦长范围初筛候选支架簇；
  3. 枚举三元组：先做总跨度粗筛 -> SVD 拟合正面直线 -> 剔除圆弧/拐角离群点 -> 二次精拟合；
  4. 严格校验几何特征：
     - 直线拟合 RMS <= max_rms_m（确保三腿共线）；
     - 总长 ≈ 1.00 m；
     - 左/中/右三腿平直段宽度分别匹配 14 cm / 16 cm / 14 cm；
     - 两个叉孔宽度均匹配 28 cm，且左右对称（|gap1 - gap2| <= gap_sym_tol_m）；
     - 左-中、中-右腿中心距分别匹配 0.43 m；
     - 叉孔防遮挡检查：两个叉孔窗口内不得有与托盘正面共面的实心障碍点；
  5. 输出雷达系/相机对齐系位姿 JSON（/pallet_lidar/pose）与 RViz2 可视化（/pallet_lidar/markers）。

坐标系约定:
  - 雷达原系 (标准 ROS LaserScan): +X 向前, +Y 向左
  - 输出对齐系 (与 /pallet/range 一致): depth_m 向前, lateral_m 向右, yaw_deg 正对=0°、右端远离为正
"""
from itertools import combinations
import json
import math

from geometry_msgs.msg import Point
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray


def fit_line_svd(pts: np.ndarray):
    """用 SVD 对 2D 点集拟合直线。

    返回:
      mean  : (2,) 点集质心
      d     : (2,) 单位方向向量
      resid : (N,) 每个点到拟合直线的垂直距离（m）
    """
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    resid = np.abs((pts - mean) @ n)
    return mean, d, resid


def _cluster_ordered_points(points: np.ndarray, cluster_dist: float, angle_step_rad: float = math.radians(0.5)):
    """对按角度有序的 2D 点云做 O(N) 距离自适应分段，并合并 0°/360° 跨零缝簇。

    在远距离（如 4~10m），0.5° 步进的相邻点间距会随距离线性增大 (r * dtheta)，
    若漏掉 1 个槽位可能超过固定 8cm 阈值，因此按局部距离自适应放宽断点阈值
    （上限 0.18m，避免跨过 28cm 叉孔把相邻支架粘连）。
    """
    p0 = points[:-1]
    p1 = points[1:]
    diffs = np.linalg.norm(p1 - p0, axis=1)
    mid_r = 0.5 * (np.linalg.norm(p0, axis=1) + np.linalg.norm(p1, axis=1))
    # 允许远距离漏 1 个激光槽位仍不断裂，上限封顶 0.18m（远小于 28cm 叉孔）
    adaptive_thresh = np.clip(
        np.maximum(cluster_dist, 2.2 * mid_r * angle_step_rad + 0.025),
        cluster_dist,
        0.18,
    )
    splits = np.where(diffs > adaptive_thresh)[0] + 1
    clusters = list(np.split(points, splits))

    # RPLIDAR 扫描角为 [0, 2*pi)，正前方 (+X) 托盘中腿会跨越 0°/360° 接缝，
    # 若首尾两点距离小于局部自适应阈值则合并为同一支架簇。
    if len(clusters) >= 2:
        seam_dist = float(np.linalg.norm(clusters[-1][-1] - clusters[0][0]))
        seam_r = 0.5 * (
            float(np.linalg.norm(clusters[-1][-1])) + float(np.linalg.norm(clusters[0][0]))
        )
        seam_thresh = min(0.18, max(cluster_dist, 2.2 * seam_r * angle_step_rad + 0.025))
        if seam_dist <= seam_thresh:
            clusters[0] = np.vstack([clusters[-1], clusters[0]])
            clusters.pop()
    return clusters


def detect_pallet(
    points,
    pallet_len=1.00,
    left_leg_m=0.14,
    mid_leg_m=0.16,
    right_leg_m=0.14,
    len_tol=0.10,
    leg_tol=0.055,
    gap_tol=0.08,
    gap_sym_tol=0.07,
    center_spacing_tol=0.06,
    cluster_dist=0.08,
    min_cluster_pts=3,
    edge_resid_m=0.015,
    max_rms_m=0.012,
    check_gap_free=True,
    angle_step_rad=math.radians(0.5),
):
    """无需 ROI，从 2D 点云 (N, 2) 中精确识别 14cm-28cm-16cm-28cm-14cm (总长 100cm) 托盘。

    已内置远距离物理自适应补偿（支持拉满至雷达 12m 硬件量程上限）：
      - 远距点间距 s = R * dtheta 增大时，自动放宽聚类断点、单腿最少点数（>3.5m 放宽到 2 点）、
        离散采样导致的腿宽收缩/叉孔略宽容差，以及远距激光测距噪声的 RMS 阈值；
      - 近距（<=2m）保持原有严格阈值，不牺牲近距抗误检能力。
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 6:
        return None

    # 理论叉孔宽度（左右对称）与理论腿中心距
    expected_gap = 0.5 * (pallet_len - left_leg_m - mid_leg_m - right_leg_m)
    expected_c_lm = 0.5 * left_leg_m + expected_gap + 0.5 * mid_leg_m      # 0.43 m
    expected_c_mr = 0.5 * mid_leg_m + expected_gap + 0.5 * right_leg_m     # 0.43 m

    # 1. 有序点云 1D 距离自适应聚类（含 0°/360° 跨零缝合并）
    raw_clusters = _cluster_ordered_points(points, cluster_dist, angle_step_rad)

    # 2. 按距离自适应单腿点数与弦长初筛候选支架簇
    legs = []
    for c in raw_clusters:
        m_c = c.mean(axis=0)
        r_c = float(np.linalg.norm(m_c))
        step_m = r_c * angle_step_rad
        # 远距离（>3.5m）14cm 腿仅能落 2~3 个点，自动放宽最少点数至 2
        req_pts = min_cluster_pts if r_c <= 3.5 else min(min_cluster_pts, 2)
        if len(c) < req_pts:
            continue
        chord = float(np.linalg.norm(c[-1] - c[0]))
        # 远距离散采样会使测得弦长最多缩水 ~1.8*step_m
        min_leg_chord = max(0.025, min(left_leg_m, mid_leg_m, right_leg_m) - leg_tol - 1.8 * step_m)
        max_leg_chord = max(left_leg_m, mid_leg_m, right_leg_m) + leg_tol + 0.06 + 0.5 * step_m
        if min_leg_chord <= chord <= max_leg_chord:
            legs.append((c, m_c, r_c))

    if len(legs) < 3:
        return None

    best = None
    # 3. 枚举 3 条候选支架组合，逐级校验 14-28-16-28-14 精确几何模板
    for (c1, m_c1, r1_c), (c2, m_c2, r2_c), (c3, m_c3, r3_c) in combinations(legs, 3):
        # 3.1 快速质心跨度粗筛（三腿质心最大间距应接近 0.86 m，滤除绝大多数无关组合）
        d12 = float(np.linalg.norm(m_c1 - m_c2))
        d23 = float(np.linalg.norm(m_c2 - m_c3))
        d13 = float(np.linalg.norm(m_c1 - m_c3))
        max_center_span = max(d12, d23, d13)
        r_avg = (r1_c + r2_c + r3_c) / 3.0
        step_m = r_avg * angle_step_rad
        expected_outer_centers = expected_c_lm + expected_c_mr             # 0.86 m
        if abs(max_center_span - expected_outer_centers) > len_tol + 0.14 + step_m:
            continue

        all_pts = np.vstack([c1, c2, c3])

        # 远距离激光测距噪声随距离略增（RPLIDAR A1 约 1% 测距抖动）
        far_extra = max(0.0, r_avg - 2.0)
        eff_edge_resid = edge_resid_m + 0.005 * far_extra
        eff_max_rms = max_rms_m + 0.004 * far_extra

        # 3.2 第一轮直线拟合：剔除支架两端圆弧/侧面反射点
        _, _, resid0 = fit_line_svd(all_pts)
        inlier_mask = resid0 <= eff_edge_resid

        n1, n2 = len(c1), len(c2)
        m1 = inlier_mask[:n1]
        m2 = inlier_mask[n1:n1 + n2]
        m3 = inlier_mask[n1 + n2:]
        if m1.sum() < 2 or m2.sum() < 2 or m3.sum() < 2:
            continue

        clean_pts = all_pts[inlier_mask]

        # 3.3 第二轮精拟合（仅用平直正面内点）
        mean, d, resid = fit_line_svd(clean_pts)
        rms = float(np.sqrt(np.mean(resid ** 2)))
        if rms > eff_max_rms:
            continue

        # 统一方向向量 d：从雷达视野左端 (+Y) 指向右端 (-Y)
        if d[1] > 0:
            d = -d
        # 法向量 n（单位向量），用于叉孔防遮挡检查
        n_vec = np.array([-d[1], d[0]])

        # 3.4 将三条腿内点投影到直线上，并按从左到右排序
        proj_segs = []
        for seg_pts in (c1[m1], c2[m2], c3[m3]):
            t_vals = (seg_pts - mean) @ d
            t_min, t_max = float(t_vals.min()), float(t_vals.max())
            proj_segs.append((t_min, t_max, 0.5 * (t_min + t_max), t_max - t_min))
        proj_segs.sort(key=lambda s: s[0])

        (l0, l1, cl, w_l), (m0, m1_t, cm, w_m), (r0, r1, cr, w_r) = proj_segs

        # 3.5 距离自适应几何校验：
        # 离散采样使腿宽实测值略偏窄（最多缩 ~1.8*step_m）、叉孔略偏宽（最多宽 ~1.8*step_m），
        # 而腿心距 (0.43m, 0.43m) 两端收缩抵消、始终无偏，是远距抗误检核心锚点。
        total_len = r1 - l0
        gap1 = m0 - l1
        gap2 = r0 - m1_t
        c_lm = cm - cl
        c_mr = cr - cm

        len_min = pallet_len - len_tol - 2.0 * step_m
        len_max = pallet_len + len_tol + 0.5 * step_m
        if not (len_min <= total_len <= len_max):
            continue

        def _leg_ok(w_meas, w_exp):
            return (w_exp - leg_tol - 1.8 * step_m) <= w_meas <= (w_exp + leg_tol + 0.5 * step_m)

        if not (_leg_ok(w_l, left_leg_m) and _leg_ok(w_m, mid_leg_m) and _leg_ok(w_r, right_leg_m)):
            continue

        gap_min = expected_gap - gap_tol - 0.5 * step_m
        gap_max = expected_gap + gap_tol + 1.8 * step_m
        if (
            not (gap_min <= gap1 <= gap_max)
            or not (gap_min <= gap2 <= gap_max)
            or abs(gap1 - gap2) > gap_sym_tol + 1.2 * step_m
        ):
            continue

        eff_center_tol = center_spacing_tol + 0.9 * step_m
        if (
            abs(c_lm - expected_c_lm) > eff_center_tol
            or abs(c_mr - expected_c_mr) > eff_center_tol
        ):
            continue

        # 3.6 叉孔中空检验：两个叉孔内部（向内缩 3cm 避开腿边）不应有与正面共面的实心障碍点
        if check_gap_free:
            rel = points - mean
            t_all = rel @ d
            n_all = np.abs(rel @ n_vec)
            margin = 0.03
            in_gap1 = (t_all > l1 + margin) & (t_all < m0 - margin)
            in_gap2 = (t_all > m1_t + margin) & (t_all < r0 - margin)
            flush_in_gaps = (in_gap1 | in_gap2) & (n_all <= eff_edge_resid * 1.5)
            if int(np.sum(flush_in_gaps)) >= 2:
                continue

        # 4. 计算托盘正面中心与偏转角（正对=0°，右端远离雷达为正）
        p_left = mean + l0 * d
        p_right = mean + r1 * d
        center = 0.5 * (p_left + p_right)
        dx, dy = float(d[0]), float(d[1])
        yaw_deg = math.degrees(math.atan2(dx, -dy))

        # 5. 综合匹配代价：直线残差 + 总长误差 + 三腿宽误差 + 腿心距误差 + 叉孔对称误差
        leg_err = abs(w_l - left_leg_m) + abs(w_m - mid_leg_m) + abs(w_r - right_leg_m)
        center_err = abs(c_lm - expected_c_lm) + abs(c_mr - expected_c_mr)
        gap_err = abs(gap1 - expected_gap) + abs(gap2 - expected_gap) + abs(gap1 - gap2)
        score = (
            rms * 10.0
            + abs(total_len - pallet_len) * 1.5
            + leg_err * 1.0
            + center_err * 1.5
            + gap_err * 0.8
        )

        if best is None or score < best["score"]:
            best = {
                "score": float(score),
                "center_x_m": float(center[0]),
                "center_y_m": float(center[1]),
                "distance_m": float(np.linalg.norm(center)),
                "yaw_deg": yaw_deg,
                "dx": dx,
                "dy": dy,
                "measured_len_m": float(total_len),
                "leg_widths_m": [round(w_l, 3), round(w_m, 3), round(w_r, 3)],
                "gaps_m": [round(float(gap1), 3), round(float(gap2), 3)],
                "center_spacings_m": [round(float(c_lm), 3), round(float(c_mr), 3)],
                "line_rms_cm": round(rms * 100.0, 2),
                "inlier_count": int(len(clean_pts)),
                "p_left": p_left,
                "p_right": p_right,
                "inliers": clean_pts,
            }
    return best


class LidarPalletNode(Node):
    """纯单雷达托盘检测 ROS 2 节点（无需 ROI，直接订阅 /scan）。"""

    def __init__(self):
        super().__init__("lidar_pallet_node")
        d = self.declare_parameter

        # 话题与扫描范围参数（默认拉满至 RPLIDAR A1 硬件最大量程 12.0 m）
        d("scan_topic", "/scan")
        d("min_range_m", 0.20)
        d("max_range_m", 12.0)
        # 仅搜索雷达前方扇区可进一步减少算力（±180° = 全 360° 无死角）
        d("fov_half_deg", 90.0)

        # 托盘精确几何模板（默认：左 14cm / 中 16cm / 右 14cm / 总长 100cm）
        d("pallet_length_m", 1.00)
        d("left_leg_m", 0.14)
        d("mid_leg_m", 0.16)
        d("right_leg_m", 0.14)
        d("length_tol_m", 0.10)
        d("leg_tol_m", 0.055)
        d("gap_tol_m", 0.08)
        d("cluster_dist_m", 0.08)
        d("edge_resid_m", 0.015)      # 超过 1.5cm 视为圆弧边缘点剔除
        d("max_rms_m", 0.012)

        # 雷达相对车体/相机参考系的外参（默认 0，直接输出雷达系对齐值）
        d("yaw_offset_deg", 0.0)      # 托盘正对摆 0° 时若雷达报 +3.5°，填 -3.5 归零
        d("offset_depth_m", 0.0)      # 雷达在参考原点前方为正，后方为负 (m)
        d("offset_lateral_m", 0.0)    # 雷达在参考原点右侧为正，左侧为负 (m)

        self.sub = self.create_subscription(
            LaserScan,
            self.get_parameter("scan_topic").value,
            self.on_scan,
            qos_profile_sensor_data,
        )
        self.pub_pose = self.create_publisher(String, "/pallet_lidar/pose", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "/pallet_lidar/markers", 10)
        self.get_logger().info(
            "纯单雷达托盘检测节点已启动（无 ROI，模板 14-16-14 / 100cm），订阅 "
            f"{self.get_parameter('scan_topic').value}"
        )

    def on_scan(self, msg: LaserScan):
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
        # 归一化角度到 [-pi, pi) 用于前方扇区筛选
        ang_wrapped = (angles + math.pi) % (2.0 * math.pi) - math.pi

        r_min = float(self.get_parameter("min_range_m").value)
        r_max = float(self.get_parameter("max_range_m").value)
        fov_rad = math.radians(float(self.get_parameter("fov_half_deg").value))

        valid = (
            np.isfinite(ranges)
            & (ranges >= r_min)
            & (ranges <= r_max)
            & (np.abs(ang_wrapped) <= fov_rad)
        )
        pts = np.column_stack(
            [ranges[valid] * np.cos(angles[valid]), ranges[valid] * np.sin(angles[valid])]
        )

        res = detect_pallet(
            pts,
            pallet_len=float(self.get_parameter("pallet_length_m").value),
            left_leg_m=float(self.get_parameter("left_leg_m").value),
            mid_leg_m=float(self.get_parameter("mid_leg_m").value),
            right_leg_m=float(self.get_parameter("right_leg_m").value),
            len_tol=float(self.get_parameter("length_tol_m").value),
            leg_tol=float(self.get_parameter("leg_tol_m").value),
            gap_tol=float(self.get_parameter("gap_tol_m").value),
            cluster_dist=float(self.get_parameter("cluster_dist_m").value),
            edge_resid_m=float(self.get_parameter("edge_resid_m").value),
            max_rms_m=float(self.get_parameter("max_rms_m").value),
            angle_step_rad=abs(float(msg.angle_increment)) if msg.angle_increment else math.radians(0.5),
        )

        if res is None:
            self.publish_markers(msg.header, None)
            return

        # 1. 用安装偏角将雷达点/向量旋转到前向对齐系（+X 前, +Y 左）
        theta = math.radians(float(self.get_parameter("yaw_offset_deg").value))
        c_th, s_th = math.cos(theta), math.sin(theta)

        cx_l, cy_l = res["center_x_m"], res["center_y_m"]
        dx_l, dy_l = res["dx"], res["dy"]

        fwd = cx_l * c_th - cy_l * s_th
        lft = cx_l * s_th + cy_l * c_th

        d_fwd = dx_l * c_th - dy_l * s_th
        d_lft = dx_l * s_th + dy_l * c_th
        if -d_lft < 0:
            d_fwd, d_lft = -d_fwd, -d_lft

        # 2. 转换为与 /pallet/range 一致的字段约定（depth_m=前, lateral_m=右）
        depth_m = fwd + float(self.get_parameter("offset_depth_m").value)
        lateral_m = -lft + float(self.get_parameter("offset_lateral_m").value)
        distance_m = math.hypot(depth_m, lateral_m)
        bearing_deg = math.degrees(math.atan2(lateral_m, depth_m))
        yaw_deg = math.degrees(math.atan2(d_fwd, -d_lft))

        # 3. 发布单条统一格式的 JSON 位姿
        out = {
            "stamp": f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}",
            "source": "lidar_only_no_roi",
            "distance_m": round(distance_m, 4),
            "depth_m": round(depth_m, 4),
            "lateral_m": round(lateral_m, 4),
            "bearing_deg": round(bearing_deg, 2),
            "yaw_deg": round(yaw_deg, 2),
            "measured_len_m": round(res["measured_len_m"], 3),
            "leg_widths_m": res["leg_widths_m"],
            "gaps_m": res["gaps_m"],
            "center_spacings_m": res["center_spacings_m"],
            "line_rms_cm": res["line_rms_cm"],
            "inlier_count": res["inlier_count"],
        }
        s = String()
        s.data = json.dumps(out, ensure_ascii=False)
        self.pub_pose.publish(s)

        # 4. 发布 RViz2 可视化 Marker
        self.publish_markers(msg.header, res)

    def publish_markers(self, header, res):
        """发布 RViz2 可视化（绿色平直内点、黄色 100cm 正面线、红色中心球）。"""
        ma = MarkerArray()
        m_pts = Marker(header=header, ns="pallet", id=0, type=Marker.POINTS)
        m_line = Marker(header=header, ns="pallet", id=1, type=Marker.LINE_STRIP)
        m_c = Marker(header=header, ns="pallet", id=2, type=Marker.SPHERE)

        if res is None:
            m_pts.action = Marker.DELETE
            m_line.action = Marker.DELETE
            m_c.action = Marker.DELETE
        else:
            m_pts.action = Marker.ADD
            m_pts.scale.x = m_pts.scale.y = 0.02
            m_pts.color.g, m_pts.color.a = 1.0, 1.0
            m_pts.points = [Point(x=float(p[0]), y=float(p[1]), z=0.02) for p in res["inliers"]]

            m_line.action = Marker.ADD
            m_line.scale.x = 0.015
            m_line.color.r, m_line.color.g, m_line.color.a = 1.0, 1.0, 1.0
            pl, pr = res["p_left"], res["p_right"]
            m_line.points = [
                Point(x=float(pl[0]), y=float(pl[1]), z=0.03),
                Point(x=float(pr[0]), y=float(pr[1]), z=0.03),
            ]

            m_c.action = Marker.ADD
            m_c.pose.position = Point(x=res["center_x_m"], y=res["center_y_m"], z=0.04)
            m_c.scale.x = m_c.scale.y = m_c.scale.z = 0.05
            m_c.color.r, m_c.color.a = 1.0, 1.0

        ma.markers.extend([m_pts, m_line, m_c])
        self.pub_mk.publish(ma)


def main():
    rclpy.init()
    node = LidarPalletNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
