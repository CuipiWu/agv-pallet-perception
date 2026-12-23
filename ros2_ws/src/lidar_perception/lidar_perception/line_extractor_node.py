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


class EuclideanClusterNode(Node):
    def __init__(self):
        super().__init__('euclidean_cluster_node')

        # 任务书核心参数：eps=0.3m, min_size=5, max_size=200
        self.declare_parameter('eps', 0.3)
        self.declare_parameter('min_size', 5)
        self.declare_parameter('max_size', 200)

        self.eps = self.get_parameter('eps').value
        self.min_size = self.get_parameter('min_size').value
        self.max_size = self.get_parameter('max_size').value

        # 使用传感器专用 QoS，避免 6Hz 雷达数据堆积延迟
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, '/lidar/obstacle_clusters', 10
        )

        self.prev_marker_count = 0
        self.get_logger().info(
            f'KD-Tree 欧氏聚类节点已启动 | eps={self.eps}m, 簇点数=[{self.min_size}, {self.max_size}]'
        )

    def scan_callback(self, msg: LaserScan):
        t0 = time.perf_counter()

        # 步骤 1：向量化过滤无效点，极坐标转 (x, y) 笛卡尔坐标
        r = np.asarray(msg.ranges, dtype=np.float32)
        angles = msg.angle_min + np.arange(len(r), dtype=np.float32) * msg.angle_increment
        valid = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)

        pts = np.column_stack((r[valid] * np.cos(angles[valid]), r[valid] * np.sin(angles[valid])))
        num_pts = len(pts)
        if num_pts < self.min_size:
            return

        # 步骤 2：构建 cKDTree 并一次性批量查询所有点的 eps 邻域（比在循环里逐点查询快得多）
        tree = cKDTree(pts)
        neighbors_list = tree.query_ball_point(pts, r=self.eps)

        # 步骤 3：DBSCAN 风格 BFS 欧氏聚类
        visited = np.zeros(num_pts, dtype=bool)
        clusters = []

        for i in range(num_pts):
            if visited[i]:
                continue
            visited[i] = True

            # 核心点预判：邻居数不足 min_size 直接跳过，大幅减少无效队列操作
            if len(neighbors_list[i]) < self.min_size:
                continue

            cluster_indices = []
            queue = deque([i])

            while queue:
                curr_idx = queue.popleft()
                cluster_indices.append(curr_idx)

                for nb_idx in neighbors_list[curr_idx]:
                    if not visited[nb_idx]:
                        visited[nb_idx] = True
                        queue.append(nb_idx)

            if self.min_size <= len(cluster_indices) <= self.max_size:
                clusters.append(pts[cluster_indices])

        # 步骤 4 & 5：计算质心、AABB 包围盒、区分人/墙体并发布 MarkerArray
        self.publish_clusters(clusters, msg.header)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.get_logger().debug(f'聚类完成: {len(clusters)} 个目标, 耗时: {elapsed_ms:.2f} ms')

    def publish_clusters(self, clusters, header):
        marker_array = MarkerArray()
        mid = 0

        for c in clusters:
            # 质心 (centroid)
            cx, cy = np.mean(c, axis=0)
            dist = float(np.hypot(cx, cy))

            # 轴对齐包围盒 (AABB: min_x, max_x, min_y, max_y)
            min_x, min_y = np.min(c, axis=0)
            max_x, max_y = np.max(c, axis=0)
            size_x = float(max_x - min_x)
            size_y = float(max_y - min_y)
            diag_len = float(np.hypot(size_x, size_y))

            # 结合包围盒尺寸简单区分行人 vs 墙体/大型障碍物
            if 0.12 <= diag_len <= 0.65:
                label = f'Person ({dist:.2f}m)'
                color = (1.0, 0.75, 0.0)  # 橙黄色：行人
            else:
                label = f'Wall/Obj [{diag_len:.2f}m] ({dist:.2f}m)'
                color = (0.0, 1.0, 0.2)  # 绿色：墙体或大型物体

            # 1. AABB 矩形包围框 (LINE_STRIP)
            box = Marker()
            box.header = header
            box.ns = 'aabb_box'
            box.id = mid
            mid += 1
            box.type = Marker.LINE_STRIP
            box.action = Marker.ADD
            box.scale.x = 0.03
            box.color.r, box.color.g, box.color.b, box.color.a = color[0], color[1], color[2], 0.9

            corners = [
                (min_x, min_y), (max_x, min_y),
                (max_x, max_y), (min_x, max_y),
                (min_x, min_y)
            ]
            box.points = [Point(x=float(px), y=float(py), z=0.0) for px, py in corners]
            marker_array.markers.append(box)

            # 2. 质心上方悬浮标签
            txt = Marker()
            txt.header = header
            txt.ns = 'cluster_text'
            txt.id = mid
            mid += 1
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = float(cx)
            txt.pose.position.y = float(cy)
            txt.pose.position.z = 0.2
            txt.scale.z = 0.14
            txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 1.0, 1.0, 1.0
            txt.text = label
            marker_array.markers.append(txt)

        # 清理多余的旧 Marker（避免 DELETEALL 闪烁）
        for old_id in range(mid, self.prev_marker_count):
            del_m = Marker()
            del_m.header = header
            del_m.ns = 'aabb_box' if old_id % 2 == 0 else 'cluster_text'
            del_m.id = old_id
            del_m.action = Marker.DELETE
            marker_array.markers.append(del_m)

        self.prev_marker_count = mid
        if marker_array.markers:
            self.marker_pub.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)
    node = EuclideanClusterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()  