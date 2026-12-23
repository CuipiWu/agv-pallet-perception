import math
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


class MyScanFilter(Node):
    """ 2D 激光点云过滤节点（盲区角度屏蔽 + 距离范围裁剪 + 孤立飞点滤波）"""

    def __init__(self):
        super().__init__('my_scan_filter')

        # 1. 可调过滤参数
        self.declare_parameter('min_valid_dist', 0.25)   # 过滤掉 40cm 以内的车身自遮挡杂波
        self.declare_parameter('max_valid_dist', 0.50)   # 过滤掉 60cm 以外的远距离散射噪点
        self.declare_parameter('blind_angle_min', 179.0) # 支架盲区起始角度(度)
        self.declare_parameter('blind_angle_max', 181.0) # 支架盲区结束角度(度)
        self.declare_parameter('jump_threshold', 0.30)   # 孤立飞点跳变阈值(米)

        self.min_dist = self.get_parameter('min_valid_dist').value
        self.max_dist = self.get_parameter('max_valid_dist').value
        self.blind_min = self.get_parameter('blind_angle_min').value
        self.blind_max = self.get_parameter('blind_angle_max').value
        self.jump_thresh = self.get_parameter('jump_threshold').value

        # 2. 订阅自制驱动发布的原始 /scan
        self.sub = self.create_subscription(
            LaserScan, '/scan', self.filter_callback, 10
        )

        # 3. 发布过滤后的干净点云话题 /scan_filtered
        self.pub = self.create_publisher(
            LaserScan, '/scan_filtered', 10
        )

        self.get_logger().info(
            f'点云过滤节点已启动！有效距离: [{self.min_dist}m ~ {self.max_dist}m], '
            f'屏蔽盲区: [{self.blind_min}° ~ {self.blind_max}°]'
        )

    def filter_callback(self, msg: LaserScan):
        raw_ranges = list(msg.ranges)
        total = len(raw_ranges)
        if total < 3:
            return

        # 第一阶段：距离范围裁剪 + 固定支架角度扇区屏蔽
        stage1_ranges = [float('inf')] * total
        for i in range(total):
            dist = raw_ranges[i]
            angle_deg = math.degrees(msg.angle_min + i * msg.angle_increment) % 360.0

            # 1) 如果落入支架遮挡盲区角度，直接置为 inf 丢弃
            if self.blind_min <= angle_deg <= self.blind_max:
                continue

            # 2) 如果超出有效测距区间，丢弃
            if not (self.min_dist <= dist <= self.max_dist):
                continue

            stage1_ranges[i] = dist

        # 第二阶段：邻域一致性滤波（消除孤立飞点噪点）
        # 原理：真正的物体表面至少由连续多个点组成；如果某一点与左右相邻点的距离差都超过阈值，判定为飞点
        clean_ranges = [float('inf')] * total
        for i in range(total):
            curr = stage1_ranges[i]
            if math.isinf(curr):
                continue

            prev_d = stage1_ranges[(i - 1) % total]
            next_d = stage1_ranges[(i + 1) % total]

            # 只要左边或右边至少有一个邻居距离差在合理范围内，就认为是真实物体点
            left_ok = (not math.isinf(prev_d)) and (abs(curr - prev_d) <= self.jump_thresh)
            right_ok = (not math.isinf(next_d)) and (abs(curr - next_d) <= self.jump_thresh)

            if left_ok or right_ok:
                clean_ranges[i] = curr

        # 封装并发布过滤后的 LaserScan 消息
        filtered_msg = LaserScan()
        filtered_msg.header = msg.header
        filtered_msg.angle_min = msg.angle_min
        filtered_msg.angle_max = msg.angle_max
        filtered_msg.angle_increment = msg.angle_increment
        filtered_msg.time_increment = msg.time_increment
        filtered_msg.scan_time = msg.scan_time
        filtered_msg.range_min = self.min_dist
        filtered_msg.range_max = self.max_dist
        filtered_msg.ranges = clean_ranges
        filtered_msg.intensities = list(msg.intensities)

        self.pub.publish(filtered_msg)


def main(args=None):
    rclpy.init(args=args)
    node = MyScanFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()