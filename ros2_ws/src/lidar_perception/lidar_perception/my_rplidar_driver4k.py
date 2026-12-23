import math
import time
import serial
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class MyRplidarDriver(Node):
    """思岚 RPLIDAR A1 串口底层驱动节点（Express 4k/s 采样模式 + 720槽位 0.5°分辨率）"""

    NUM_SLOTS = 720
    ANGLE_STEP_DEG = 0.5
    CAPSULE_LEN = 84

    def __init__(self):
        super().__init__('my_rplidar_driver')

        # 1. 声明串口与坐标系参数
        self.declare_parameter('serial_port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('frame_id', 'laser')

        self.port = self.get_parameter('serial_port').value
        self.baudrate = self.get_parameter('baudrate').value
        self.frame_id = self.get_parameter('frame_id').value

        # 2. 使用传感器专用 BestEffort QoS 发布 /scan
        self.scan_pub = self.create_publisher(
            LaserScan, '/scan', qos_profile_sensor_data
        )

        # 3. 初始化并打开串口硬件
        try:
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                bytesize=serial.EIGHTBITS,
                timeout=0.05,
            )
        except Exception as e:
            self.get_logger().error(f'打开雷达串口 {self.port} 失败：{e}')
            raise

        self.get_logger().info(f'成功打开串口 {self.port} (波特率 {self.baudrate})')
        self._start_motor_and_express_scan()

    def _start_motor_and_express_scan(self):
        """发送思岚 A1 Express 扫描控制序列 (0xA5 0x82)"""
        self.ser.dtr = False
        time.sleep(0.2)

        # 发送停止指令确保进入空闲态
        self.ser.write(b'\xA5\x25')
        time.sleep(0.1)
        self.ser.reset_input_buffer()

        # 发送 Express 扫描指令: A5 82 + 载荷长度 05 + 5字节全0参数 + 异或校验和 22
        express_cmd = b'\xA5\x82\x05\x00\x00\x00\x00\x00\x22'
        self.ser.write(express_cmd)
        self.get_logger().info('已发送 EXPRESS_SCAN 指令 (0xA5 0x82)，等待雷达握手...')

        # 等待 7 字节应答报文头: A5 5A 54 00 00 40 82
        self.ser.timeout = 1.0
        descriptor = self.ser.read(7)
        self.ser.timeout = 0.05

        if (len(descriptor) != 7 or
                descriptor[0] != 0xA5 or
                descriptor[1] != 0x5A or
                descriptor[6] != 0x82):
            self.get_logger().error(f'Express 模式握手异常：{descriptor.hex()}，请检查固件版本或接线！')
            raise RuntimeError('RPLIDAR Express 模式握手失败')

        self.get_logger().info('Express 模式握手成功！4k/s 高密度采样 (720槽位) 已启动...')

    @staticmethod
    def _decode_signed_6bit(val: int) -> float:
        """将 6 位无符号整数转换为带符号定点小数（单位：1/8 度）"""
        if val & 0x20:
            val -= 64
        return val / 8.0

    def _parse_capsule_cabins(self, cap: bytes, prev_angle_deg: float, curr_angle_deg: float):
        """
        从单个 84 字节 Capsule 中解算 32 个测距点的 (角度, 距离) 序列。
        由于第 k 个点角度依赖当前胶囊与下一胶囊的起始角差值，因此延迟一个胶囊完成插值。
        """
        angle_diff = (curr_angle_deg - prev_angle_deg) % 360.0
        angle_step = angle_diff / 32.0
        points = []

        for k in range(16):
            offset = 4 + k * 5
            b0 = cap[offset]
            b1 = cap[offset + 1]
            b2 = cap[offset + 2]
            b3 = cap[offset + 3]
            b4 = cap[offset + 4]

            # 提取两组距离 (毫米 -> 米)
            dist1_mm = ((b1 & 0xFC) << 6) | b0
            dist2_mm = ((b3 & 0xFC) << 6) | b2

            # 提取两组角度微调补偿 (度)
            dt1 = self._decode_signed_6bit(((b0 & 0x03) << 4) | (b4 & 0x0F))
            dt2 = self._decode_signed_6bit(((b2 & 0x03) << 4) | (b4 >> 4))

            # 点 2k
            if dist1_mm > 0:
                ang1 = (prev_angle_deg + angle_step * (2 * k) - dt1) % 360.0
                points.append((ang1, dist1_mm / 1000.0))

            # 点 2k + 1
            if dist2_mm > 0:
                ang2 = (prev_angle_deg + angle_step * (2 * k + 1) - dt2) % 360.0
                points.append((ang2, dist2_mm / 1000.0))

        return points

    def read_and_publish_loop(self):
        """批量读取串口数据流，同步 84 字节 Capsule 并按 720 槽位发布整圈扫描"""
        ranges_720 = [float('inf')] * self.NUM_SLOTS
        intensities_720 = [0.0] * self.NUM_SLOTS

        scan_start_stamp = self.get_clock().now().to_msg()
        last_cycle_mono = time.monotonic()
        point_count = 0
        rx_buffer = bytearray()

        prev_capsule = None
        prev_start_angle = 0.0
        prev_s_bit = 0

        while rclpy.ok():
            waiting = self.ser.in_waiting
            chunk = self.ser.read(waiting if waiting > 0 else 128)
            if chunk:
                rx_buffer.extend(chunk)

            idx = 0
            buf_len = len(rx_buffer)

            while buf_len - idx >= self.CAPSULE_LEN:
                b0 = rx_buffer[idx]
                b1 = rx_buffer[idx + 1]

                # 1. 同步头检查：b0 高4位必须为 0xA，b1 高4位必须为 0x5
                if (b0 >> 4) != 0xA or (b1 >> 4) != 0x5:
                    idx += 1
                    continue

                # 2. 异或校验和检查（低4位拼接成 8 位校验和）
                expected_cs = ((b1 & 0x0F) << 4) | (b0 & 0x0F)
                calc_cs = 0
                for j in range(idx + 2, idx + self.CAPSULE_LEN):
                    calc_cs ^= rx_buffer[j]

                if calc_cs != expected_cs:
                    idx += 1
                    continue

                # 提取合法的 84 字节胶囊
                cap = bytes(rx_buffer[idx: idx + self.CAPSULE_LEN])
                idx += self.CAPSULE_LEN

                b2, b3 = cap[2], cap[3]
                s_bit = (b3 >> 7) & 0x01
                start_angle_q6 = ((b3 & 0x7F) << 8) | b2
                curr_start_angle = (start_angle_q6 / 64.0) % 360.0

                # 3. 若已有前一个缓存胶囊，利用当前胶囊的起始角完成前一个胶囊 32 点的角度插值
                if prev_capsule is not None:
                    # 检测到上一胶囊带有新圈起始标志 S=1，且已累积一圈有效点数时发布 LaserScan
                    if prev_s_bit == 1 and point_count > 200:
                        now_mono = time.monotonic()
                        actual_scan_time = now_mono - last_cycle_mono
                        last_cycle_mono = now_mono

                        self._publish_laserscan(
                            ranges_720, intensities_720, scan_start_stamp, actual_scan_time
                        )

                        ranges_720 = [float('inf')] * self.NUM_SLOTS
                        intensities_720 = [0.0] * self.NUM_SLOTS
                        scan_start_stamp = self.get_clock().now().to_msg()
                        point_count = 0

                    decoded_pts = self._parse_capsule_cabins(
                        prev_capsule, prev_start_angle, curr_start_angle
                    )
                    for angle_deg, distance_m in decoded_pts:
                        if 0.15 <= distance_m <= 12.0:
                            ros_angle_deg = (360.0 - angle_deg) % 360.0
                            slot_idx = int(round(ros_angle_deg * 2.0)) % self.NUM_SLOTS
                            if distance_m < ranges_720[slot_idx]:
                                ranges_720[slot_idx] = distance_m
                                intensities_720[slot_idx] = 47.0  # Express模式无独立quality字段，赋标准有效强度
                            point_count += 1

                # 缓存当前胶囊供下一轮角度差分插值
                prev_capsule = cap
                prev_start_angle = curr_start_angle
                prev_s_bit = s_bit

            if idx > 0:
                del rx_buffer[:idx]
            if len(rx_buffer) > 8192:
                rx_buffer.clear()

    def _publish_laserscan(self, ranges_720, intensities_720, stamp, scan_time: float):
        """封装 720 槽位标准 LaserScan 消息"""
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id

        step_rad = math.radians(self.ANGLE_STEP_DEG)
        msg.angle_min = 0.0
        msg.angle_max = 2.0 * math.pi - step_rad
        msg.angle_increment = step_rad
        msg.scan_time = float(scan_time) if 0.05 <= scan_time <= 0.5 else 0.15
        msg.time_increment = msg.scan_time / float(self.NUM_SLOTS)
        msg.range_min = 0.15
        msg.range_max = 12.0

        msg.ranges = ranges_720
        msg.intensities = intensities_720

        self.scan_pub.publish(msg)

    def stop_hardware(self):
        """退出时安全停止扫描并切断电机电源"""
        if hasattr(self, 'ser') and self.ser.is_open:
            try:
                self.ser.write(b'\xA5\x25')
                time.sleep(0.05)
                self.ser.dtr = True
                self.ser.close()
                self.get_logger().info('已安全停止雷达电机并关闭串口。')
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = MyRplidarDriver()
    try:
        node.read_and_publish_loop()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_hardware()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()