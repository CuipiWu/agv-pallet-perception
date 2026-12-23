import time
from collections import deque
import numpy as np
from scipy.spatial import cKDTree

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray


class LShapeVehicleDetectorNode(Node):
    def __init__(self):
        super().__init__('l_shape_vehicle_detector')

        #增加长宽比限制
        self.length_width_ratio_max = 2.0  # 允许范围长宽比最大值

        
        self.declare_parameter('eps', 0.05)             # 收紧至 10cm，防止与背景粘连
        self.declare_parameter('min_size', 5)           # 至少 3 个点即可成簇
        self.declare_parameter('max_size', 150)         # 限制最大点数，直接排除长墙体
        self.declare_parameter('angle_step_deg', 1.0)   # 步长细化至 1度，提升小物体角度精度

        # --- 新增：局部ROI搜索、目标跟踪与记忆缓存参数 ---
        self.declare_parameter('roi_radius', 0.30)      # 下一帧基于前一帧位置的局部搜索半径 (30cm)
        self.declare_parameter('reid_radius', 0.40)     # 消失后在记忆缓存位置附近重新找回的匹配半径 (40cm)
        self.declare_parameter('max_lost_frames', 15)   # 消失目标位置记忆缓存保留帧数 (6Hz下约2.5秒)

        self.eps = self.get_parameter('eps').value
        self.min_size = self.get_parameter('min_size').value
        self.max_size = self.get_parameter('max_size').value
        self.roi_radius = self.get_parameter('roi_radius').value
        self.reid_radius = self.get_parameter('reid_radius').value
        self.max_lost_frames = self.get_parameter('max_lost_frames').value

        step = self.get_parameter('angle_step_deg').value
        self.search_thetas = np.deg2rad(np.arange(0.0, 90.0, step, dtype=np.float32))
        self.cos_t = np.cos(self.search_thetas)
        self.sin_t = np.sin(self.search_thetas)

        # --- 新增：跟踪状态管理与唯一字母命名生成器 ---
        self.next_label_idx = 0       # 唯一命名序号计数器 (0->A, 1->B, 2->C...)
        self.active_tracks = []       # 当前帧连续跟踪中的活跃目标列表
        self.lost_cache = []          # 消失目标的记忆位置缓存列表 (用于遮挡重现后快速找回原命名)

        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, '/lidar/vehicle_obb', 10
        )

        self.prev_obj_count = 0
        self.get_logger().info('小目标 L 型拟合与旋转包围框节点已启动 (适配 20x30cm 盒子 + ROI连续跟踪与记忆缓存)')

    def _generate_unique_name(self) -> str:
        """
        生成唯一字母代号：0->'A', 1->'B', ..., 25->'Z', 26->'AA', 27->'AB'...
        保证整个运行周期内每个新出现的 L 型障碍物拥有全局唯一标识。
        """
        idx = self.next_label_idx
        self.next_label_idx += 1
        name = ''
        while idx >= 0:
            name = chr(ord('A') + (idx % 26)) + name
            idx = idx // 26 - 1
        return name

    def _is_valid_obb(self, obb: dict) -> bool:
        """封装原有的尺寸与长宽比过滤条件，供局部搜索和全局搜索共同调用"""
        # 适配 20x30cm 盒子的尺寸过滤窗口（留出测距误差与单侧遮挡余量）
        if 0.02 <= obb['width'] <= 0.45 and 0.06 <= obb['length'] <= 0.55:
            # 增加长宽比限制
            if obb['length'] / max(obb['width'], 1e-5) <= self.length_width_ratio_max:
                return True
        return False

    def _smooth_obb_pose(self, prev_obb: dict, new_obb: dict) -> dict:
        """
        对连续跟踪目标的 Yaw 角度进行跨帧平滑，消除 -90°/+90° 边界跳变与测距抖动
        """
        old_yaw = prev_obb['yaw']
        new_yaw = new_obb['yaw']
        diff = new_yaw - old_yaw
        if diff > np.pi / 2.0:
            new_yaw -= np.pi
        elif diff < -np.pi / 2.0:
            new_yaw += np.pi
        smoothed_yaw = 0.7 * new_yaw + 0.3 * old_yaw
        new_obb['yaw'] = float(smoothed_yaw)
        new_obb['yaw_deg'] = float(np.rad2deg(smoothed_yaw))
        return new_obb

    def scan_callback(self, msg: LaserScan):
        r = np.asarray(msg.ranges, dtype=np.float32)
        angles = msg.angle_min + np.arange(len(r), dtype=np.float32) * msg.angle_increment
        # 限制检测距离在 0.15m ~ 3.0m 内，减少远端墙壁干扰
        valid = np.isfinite(r) & (r >= msg.range_min) & (r <= min(msg.range_max, 3.0))
        pts = np.column_stack((r[valid] * np.cos(angles[valid]), r[valid] * np.sin(angles[valid])))

        if len(pts) < self.min_size:
            return

        # 记录全图哪些点已被当前活跃目标认领，避免后续重复聚类计算（加速核心）
        claimed_mask = np.zeros(len(pts), dtype=bool)
        next_active_tracks = []
        newly_lost_tracks = []

        # =========================================================================
        # 阶段 1：【局部 ROI 优先搜索】基于前一帧活跃目标的位置预测范围直接搜索
        # =========================================================================
        for trk in self.active_tracks:
            # 根据上一帧位置 + 帧间位移速度，预测当前帧目标中心位置
            pred_center = trk['obb']['center'] + trk['vel']

            # 仅提取距离预测中心 <= roi_radius 的局部点云子集，无需全图搜索
            dists_sq = (pts[:, 0] - pred_center[0]) ** 2 + (pts[:, 1] - pred_center[1]) ** 2
            roi_indices = np.where((~claimed_mask) & (dists_sq <= self.roi_radius ** 2))[0]

            matched_obb = None
            if len(roi_indices) >= self.min_size:
                roi_pts = pts[roi_indices]
                # 仅在极小的局部点云子集上做聚类，速度极快
                local_clusters = self.euclidean_cluster(roi_pts)

                best_dist = float('inf')
                for c in local_clusters:
                    obb = self.fit_l_shape_obb(c)
                    if self._is_valid_obb(obb):
                        dist_to_pred = float(np.linalg.norm(obb['center'] - pred_center))
                        if dist_to_pred < best_dist:
                            best_dist = dist_to_pred
                            matched_obb = obb

            if matched_obb is not None:
                # 匹配成功：更新速度估计（一阶指数平滑）与角度平滑，保持连续跟踪
                instant_vel = matched_obb['center'] - trk['obb']['center']
                trk['vel'] = 0.6 * instant_vel + 0.4 * trk['vel']
                trk['obb'] = self._smooth_obb_pose(trk['obb'], matched_obb)
                trk['hits'] += 1
                trk['lost_count'] = 0
                next_active_tracks.append(trk)

                # 将该目标包围盒附近的原始点标记为“已认领”，后续全局搜索直接跳过
                claim_r = max(matched_obb['length'], matched_obb['width']) * 0.75 + self.eps
                obj_dists_sq = (pts[:, 0] - matched_obb['center'][0]) ** 2 + (pts[:, 1] - matched_obb['center'][1]) ** 2
                claimed_mask[obj_dists_sq <= claim_r ** 2] = True
            else:
                # 本帧在局部 ROI 内未找到该目标：转入记忆位置缓存，防止遮挡丢号
                trk['lost_count'] = 1
                # 目标消失后速度逐渐衰减，保持在最后已知位置附近等待重现
                trk['vel'] = trk['vel'] * 0.5
                newly_lost_tracks.append(trk)

        # =========================================================================
        # 阶段 2：【剩余点云全局聚类】仅对未被局部 ROI 认领的剩余点云执行全图检测
        # =========================================================================
        unclaimed_pts = pts[~claimed_mask]
        unmatched_obbs = []
        if len(unclaimed_pts) >= self.min_size:
            clusters = self.euclidean_cluster(unclaimed_pts)
            for c in clusters:
                obb = self.fit_l_shape_obb(c)
                if self._is_valid_obb(obb):
                    unmatched_obbs.append(obb)

        # =========================================================================
        # 阶段 3：【记忆缓存重识别】检查新检测到的框是否落在消失目标的记忆缓存位置内
        # =========================================================================
        all_lost_pool = self.lost_cache + newly_lost_tracks
        surviving_lost_cache = []

        for obb in unmatched_obbs:
            best_cache_idx = -1
            best_cache_dist = self.reid_radius

            # 在消失目标记忆缓存中寻找距离最近的匹配项
            for idx, lost_trk in enumerate(all_lost_pool):
                # 记忆位置 = 消失前最后位置 + 衰减后的惯性位移
                mem_pos = lost_trk['obb']['center'] + lost_trk['vel']
                dist = float(np.linalg.norm(obb['center'] - mem_pos))
                if dist < best_cache_dist:
                    best_cache_dist = dist
                    best_cache_idx = idx

            if best_cache_idx != -1:
                # 命中记忆缓存！目标重新出现，直接继承原有的唯一名称（如 'A'）
                recovered_trk = all_lost_pool.pop(best_cache_idx)
                recovered_trk['obb'] = self._smooth_obb_pose(recovered_trk['obb'], obb)
                recovered_trk['vel'] = np.zeros(2, dtype=np.float32)  # 重现首帧清零瞬时速度防跳变
                recovered_trk['lost_count'] = 0
                recovered_trk['hits'] += 1
                next_active_tracks.append(recovered_trk)
                self.get_logger().info(f"目标 [{recovered_trk['name']}] 从记忆位置缓存中重新找回！")
            else:
                # 确认为全新出现的 L 型障碍物，分配唯一字母名称（A, B, C...）
                new_name = self._generate_unique_name()
                next_active_tracks.append({
                    'name': new_name,
                    'obb': obb,
                    'vel': np.zeros(2, dtype=np.float32),
                    'hits': 1,
                    'lost_count': 0,
                })
                self.get_logger().info(f"发现新目标，分配唯一代号: [{new_name}]")

        # 更新仍处于消失状态的记忆缓存生命周期，超过 max_lost_frames 则彻底清理
        for lost_trk in all_lost_pool:
            # 如果是上一轮已在缓存中的目标，递增丢失帧数；刚进入缓存的保持 1
            if lost_trk not in newly_lost_tracks:
                lost_trk['lost_count'] += 1
            if lost_trk['lost_count'] <= self.max_lost_frames:
                surviving_lost_cache.append(lost_trk)

        self.active_tracks = next_active_tracks
        self.lost_cache = surviving_lost_cache

        # 汇总当前帧所有活跃跟踪目标（附带唯一名称与搜索框信息）进行可视化发布
        obb_results = []
        for trk in self.active_tracks:
            obb_item = trk['obb'].copy()
            obb_item['name'] = trk['name']
            obb_results.append(obb_item)

        self.publish_obb_markers(obb_results, msg.header)

    def euclidean_cluster(self, pts: np.ndarray):
        num_pts = len(pts)
        tree = cKDTree(pts)
        neighbors_list = tree.query_ball_point(pts, r=self.eps)
        visited = np.zeros(num_pts, dtype=bool)
        clusters = []

        for i in range(num_pts):
            if visited[i]:
                continue
            visited[i] = True
            if len(neighbors_list[i]) < self.min_size:
                continue

            cluster_idx = []
            queue = deque([i])
            while queue:
                curr = queue.popleft()
                cluster_idx.append(curr)
                for nb in neighbors_list[curr]:
                    if not visited[nb]:
                        visited[nb] = True
                        queue.append(nb)

            if self.min_size <= len(cluster_idx) <= self.max_size:
                clusters.append(pts[cluster_idx])
        return clusters

    def fit_l_shape_obb(self, pts: np.ndarray) -> dict:
        """
        基于边界距离方差最小化（Variance Criterion）的 L-Shape 拟合：
        相比纯距离和，能有效防止 20x30cm 小目标在噪点下塌缩成对角线。
        """
        c1 = pts[:, 0:1] * self.cos_t + pts[:, 1:2] * self.sin_t
        c2 = -pts[:, 0:1] * self.sin_t + pts[:, 1:2] * self.cos_t

        c1_min, c1_max = np.min(c1, axis=0), np.max(c1, axis=0)
        c2_min, c2_max = np.min(c2, axis=0), np.max(c2, axis=0)

        d1 = np.minimum(c1_max - c1, c1 - c1_min)
        d2 = np.minimum(c2_max - c2, c2 - c2_min)

        # 将点按归属分配到较近的边，分别计算两侧边距离的方差之和
        mask_e1 = d1 < d2
        scores = np.zeros(len(self.search_thetas), dtype=np.float32)

        for k in range(len(self.search_thetas)):
            m1 = mask_e1[:, k]
            v1 = np.var(d1[m1, k]) if np.any(m1) else 0.0
            v2 = np.var(d2[~m1, k]) if np.any(~m1) else 0.0
            scores[k] = v1 + v2

        best_k = int(np.argmin(scores))
        best_th = float(self.search_thetas[best_k])

        e1 = np.array([self.cos_t[best_k], self.sin_t[best_k]], dtype=np.float32)
        e2 = np.array([-self.sin_t[best_k], self.cos_t[best_k]], dtype=np.float32)

        min1, max1 = float(c1_min[best_k]), float(c1_max[best_k])
        min2, max2 = float(c2_min[best_k]), float(c2_max[best_k])

        corners = [
            min1 * e1 + min2 * e2,
            max1 * e1 + min2 * e2,
            max1 * e1 + max2 * e2,
            min1 * e1 + max2 * e2,
        ]
        center = 0.5 * (min1 + max1) * e1 + 0.5 * (min2 + max2) * e2

        len1, len2 = max1 - min1, max2 - min2
        if len1 >= len2:
            length, width, yaw = len1, len2, best_th
        else:
            length, width, yaw = len2, len1, best_th + np.pi / 2.0

        if yaw >= np.pi / 2.0:
            yaw -= np.pi

        return {
            'corners': corners,
            'center': center,
            'length': length,
            'width': width,
            'yaw': yaw,
            'yaw_deg': float(np.rad2deg(yaw)),
        }

    def publish_obb_markers(self, obb_list, header):
        marker_array = MarkerArray()

        for i, obb in enumerate(obb_list):
            cx, cy = float(obb['center'][0]), float(obb['center'][1])
            yaw = obb['yaw']
            obj_name = obb.get('name', '?')

            box = Marker()
            box.header = header
            box.ns = 'obb_box'
            box.id = i
            box.type = Marker.LINE_STRIP
            box.action = Marker.ADD
            box.scale.x = 0.02  # 细线框，适配 20x30cm 小盒子
            box.color.r, box.color.g, box.color.b, box.color.a = 0.0, 0.9, 1.0, 1.0

            pts_closed = obb['corners'] + [obb['corners'][0]]
            box.points = [Point(x=float(p[0]), y=float(p[1]), z=0.0) for p in pts_closed]
            marker_array.markers.append(box)

            arrow = Marker()
            arrow.header = header
            arrow.ns = 'obb_arrow'
            arrow.id = i
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow_len = max(obb['length'] * 0.8, 0.18)
            arrow.points = [
                Point(x=cx, y=cy, z=0.03),
                Point(x=cx + arrow_len * np.cos(yaw), y=cy + arrow_len * np.sin(yaw), z=0.03),
            ]
            arrow.scale.x = 0.015
            arrow.scale.y = 0.035
            arrow.scale.z = 0.05
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 1.0, 0.5, 0.0, 1.0
            marker_array.markers.append(arrow)

            # --- 新增：在 RViz2 中绘制当前目标的局部 ROI 搜索半径范围圈 (淡黄色细环) ---
            roi_circle = Marker()
            roi_circle.header = header
            roi_circle.ns = 'obb_roi'
            roi_circle.id = i
            roi_circle.type = Marker.LINE_STRIP
            roi_circle.action = Marker.ADD
            roi_circle.scale.x = 0.006
            roi_circle.color.r, roi_circle.color.g, roi_circle.color.b, roi_circle.color.a = 1.0, 0.9, 0.2, 0.45
            circle_angles = np.linspace(0.0, 2.0 * np.pi, 25)
            roi_circle.points = [
                Point(x=float(cx + self.roi_radius * np.cos(a)),
                      y=float(cy + self.roi_radius * np.sin(a)), z=0.0)
                for a in circle_angles
            ]
            marker_array.markers.append(roi_circle)

            txt = Marker()
            txt.header = header
            txt.ns = 'obb_text'
            txt.id = i
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = cx
            txt.pose.position.y = cy
            txt.pose.position.z = 0.18
            txt.scale.z = 0.09
            txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 1.0, 1.0, 1.0
            # 在悬浮文字第一行显示唯一字母代号 [A], [B], [C]...
            txt.text = f"[{obj_name}] Yaw:{obb['yaw_deg']:.1f}deg\n{obb['length']:.2f}x{obb['width']:.2f}m"
            marker_array.markers.append(txt)

        curr_count = len(obb_list)
        for old_i in range(curr_count, self.prev_obj_count):
            for ns in ('obb_box', 'obb_arrow', 'obb_roi', 'obb_text'):
                del_m = Marker()
                del_m.header = header
                del_m.ns = ns
                del_m.id = old_i
                del_m.action = Marker.DELETE
                marker_array.markers.append(del_m)

        self.prev_obj_count = curr_count
        if marker_array.markers:
            self.marker_pub.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)
    node = LShapeVehicleDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()