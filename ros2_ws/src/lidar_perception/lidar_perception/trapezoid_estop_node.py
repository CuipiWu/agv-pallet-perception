import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
import numpy as np


class TrapezoidEStopNode(Node):
    def __init__(self):
        super().__init__('trapezoid_estop_node')

        # 1. 声明几何与防抖参数（单位：米）
        self.declare_parameter('x_min', 0.15)          # 梯形近端距雷达中心距离（避开近端盲区）
        self.declare_parameter('height', 0.15)         # 梯形高度 h = 15cm
        self.declare_parameter('bottom_width', 0.15)   # 近端底边 = 15cm
        self.declare_parameter('top_width', 0.25)      # 远端底边 = 25cm
        self.declare_parameter('y_offset', -0.15)       # 横向偏移量：正值向左(左雷达)，负值向右(右雷达)，0居中
        self.declare_parameter('debounce_frames', 5)   # 5帧防抖动
        self.declare_parameter('min_points', 2)        # 单帧至少命中2个点才算有效触发（抗孤立噪点）

        self.x_min = self.get_parameter('x_min').value
        self.h = self.get_parameter('height').value
        self.w1 = self.get_parameter('bottom_width').value
        self.w2 = self.get_parameter('top_width').value
        self.debounce_target = self.get_parameter('debounce_frames').value
        self.min_points = self.get_parameter('min_points').value

        self.x_max = self.x_min + self.h
        self.half_w1 = self.w1 / 2.0
        self.slope = (self.w2 - self.w1) / (2.0 * self.h)

        # 防抖状态计数器
        self.hit_streak = 0
        self.clear_streak = 0
        self.is_estop_active = False

        # 2. 订阅 /scan（使用传感器专用 BestEffort QoS 策略）
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            qos_profile_sensor_data
        )

        # 3. 发布急停布尔标志与 RViz 可视化多边形
        self.estop_pub = self.create_publisher(Bool, '/emergency_stop', 10)
        self.marker_pub = self.create_publisher(Marker, '/estop_zone_marker', 10)

        self.get_logger().info(
            f'梯形急停节点已启动 | X:[{self.x_min:.2f}, {self.x_max:.2f}]m, '
            f'宽:{self.w1:.2f}->{self.w2:.2f}m, 初始Y偏移:{self.get_parameter("y_offset").value:.2f}m'
        )

    def scan_callback(self, msg: LaserScan):
        # 实时读取 y_offset 参数，支持运行期间随时切换左右雷达位置
        y_offset = self.get_parameter('y_offset').value

        ranges = np.array(msg.ranges, dtype=np.float32)
        num_points = len(ranges)

        # 生成每个扫描点对应的角度数组
        angles = msg.angle_min + np.arange(num_points, dtype=np.float32) * msg.angle_increment

        # 过滤无效测距值（inf, nan 及超出传感器量程的点）
        valid_mask = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        valid_ranges = ranges[valid_mask]
        valid_angles = angles[valid_mask]

        # 极坐标转雷达直角坐标系（雷达保持在原点 (0, 0) 中心）
        x = valid_ranges * np.cos(valid_angles)
        y = valid_ranges * np.sin(valid_angles)

        # 梯形区域掩码判断（围绕 y_offset 中心线对称）
        in_x_range = (x >= self.x_min) & (x <= self.x_max)
        y_limit = self.half_w1 + self.slope * (x - self.x_min)
        in_y_range = np.abs(y - y_offset) <= y_limit

        points_in_zone = int(np.sum(in_x_range & in_y_range))
        frame_triggered = points_in_zone >= self.min_points

        # 5帧防抖动状态机
        if frame_triggered:
            self.hit_streak += 1
            self.clear_streak = 0
        else:
            self.clear_streak += 1
            self.hit_streak = 0

        if not self.is_estop_active and self.hit_streak >= self.debounce_target:
            self.is_estop_active = True
            self.trigger_alarm(points_in_zone, y_offset)
        elif self.is_estop_active and self.clear_streak >= self.debounce_target:
            self.is_estop_active = False
            self.get_logger().info('急停区障碍物已清除，解除急停状态。')

        # 持续发布急停状态信号供底盘控制节点订阅
        estop_msg = Bool()
        estop_msg.data = self.is_estop_active
        self.estop_pub.publish(estop_msg)

        # 发布可视化框（随 y_offset 实时左右移动，雷达保持在原点）
        self.publish_zone_marker(msg.header, y_offset)

    def trigger_alarm(self, hit_count: int, y_offset: float):
        side = '左侧' if y_offset > 0 else ('右侧' if y_offset < 0 else '正前')
        self.get_logger().error(
            f'【急停警报】{side}梯形保护区(Y偏移={y_offset:.2f}m)检测到障碍物！(连续 {self.hit_streak} 帧命中, 当前点数: {hit_count})'
        )
        print('\a', end='', flush=True)

    def publish_zone_marker(self, header, y_offset: float):
        marker = Marker()
        marker.header = header
        marker.ns = 'estop_trapezoid'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.01  # 线宽 1cm

        if self.is_estop_active:
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 0.0, 0.0, 1.0
        else:
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.0, 1.0, 0.2, 0.9

        half_w2 = self.w2 / 2.0
        # 所有顶点的 Y 坐标叠加 y_offset，实现梯形框左右平移
        corners = [
            (self.x_min, y_offset - self.half_w1),
            (self.x_max, y_offset - half_w2),
            (self.x_max, y_offset + half_w2),
            (self.x_min, y_offset + self.half_w1),
            (self.x_min, y_offset - self.half_w1),
        ]
        for cx, cy in corners:
            p = Point()
            p.x, p.y, p.z = float(cx), float(cy), 0.0
            marker.points.append(p)

        self.marker_pub.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = TrapezoidEStopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()