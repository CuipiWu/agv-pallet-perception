import math
import time
import serial
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class MyRplidarDriver(Node):
    """思岚 RPLIDAR A1 串口底层驱动节点（720槽位 0.5°分辨率 + 批量缓冲防丢包版）"""

    NUM_SLOTS = 720
    ANGLE_STEP_DEG = 0.5

    def __init__(self):
        super().__init__('my_rplidar_driver')

        # 1. 声明串口、坐标系与前方扇形裁剪参数
        self.declare_parameter('serial_port', '/dev/ttyUSB0')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('frame_id', 'laser')
        # 前方有效半视场角（度）：例如 60.0 表示仅保留 [-60°, +60°] 前方 120° 扇区，
        # 其余方向在驱动层直接屏蔽；设为 180.0 表示全 360° 输出。
        self.declare_parameter('fov_half_deg', 180.0)

        self.port = self.get_parameter('serial_port').value
        self.baudrate = self.get_parameter('baudrate').value
        self.frame_id = self.get_parameter('frame_id').value
        self.fov_half_deg = float(self.get_parameter('fov_half_deg').value)
        self.fov_half_deg = max(5.0, min(180.0, self.fov_half_deg))

        if self.fov_half_deg < 179.9:
            self.half_slots = int(round(self.fov_half_deg / self.ANGLE_STEP_DEG))
            self.out_slots = 2 * self.half_slots + 1
        else:
            self.half_slots = 0
            self.out_slots = self.NUM_SLOTS
        self._last_stat_mono = 0.0

        # 2. 使用传感器专用 BestEffort QoS 发布 /scan，避免下游订阅堆积延迟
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
                timeout=0.05,  # 短超时配合批量读取，防止阻塞
            )
        except Exception as e:
            self.get_logger().error(f'打开雷达串口 {self.port} 失败：{e}')
            raise

        self.get_logger().info(f'成功打开串口 {self.port} (波特率 {self.baudrate})')
        self._start_motor_and_scan()

    def _start_motor_and_scan(self):
        """发送思岚 A1 硬件控制序列：启动电机 -> 停止复位 -> 清空缓存 -> 发送 SCAN 命令"""
        self.ser.dtr = False
        time.sleep(0.2)

        # 发送停止指令确保进入空闲态，等待电机转速稳定
        self.ser.write(b'\xA5\x25')
        time.sleep(0.1)
        self.ser.reset_input_buffer()

        # 发送标准扫描指令 0xA5 0x20
        self.ser.write(b'\xA5\x20')
        self.get_logger().info('已发送 SCAN 测距指令 (0xA5 0x20)，等待雷达握手...')

        # 临时调大超时等待 7 字节应答报文头 (A5 5A 05 00 00 40 81)
        self.ser.timeout = 1.0
        descriptor = self.ser.read(7)
        self.ser.timeout = 0.05

        if len(descriptor) != 7 or descriptor[0] != 0xA5 or descriptor[1] != 0x5A:
            self.get_logger().error(f'雷达应答头异常：{descriptor.hex()}，请检查接线或波特率！')
            raise RuntimeError('RPLIDAR 握手失败')

        self.get_logger().info(
            f'雷达握手成功！0.5°分辨率扫描已启动，前方扇区=±{self.fov_half_deg:.1f}° '
            f'(输出槽位 {self.out_slots})...'
        )

    def read_and_publish_loop(self):
        """批量读取串口数据至内存缓冲，字节级滑窗对齐帧头，按前方扇区或全圈输出"""
        ranges_out = [float('inf')] * self.out_slots
        intensities_out = [0.0] * self.out_slots

        scan_start_stamp = self.get_clock().now().to_msg()
        last_cycle_mono = time.monotonic()
        raw_point_count = 0
        rx_buffer = bytearray()

        while rclpy.ok():
            # 批量读取当前串口缓冲区所有可用字节（大幅减少系统调用，防止 FIFO 溢出丢包）
            waiting = self.ser.in_waiting
            chunk = self.ser.read(waiting if waiting > 0 else 64)
            if chunk:
                rx_buffer.extend(chunk)

            # 在内存中解析完整的 5 字节数据包
            idx = 0
            buf_len = len(rx_buffer)
            while buf_len - idx >= 5:
                b0 = rx_buffer[idx]
                b1 = rx_buffer[idx + 1]

                # 校验位检查：Byte0 的 bit0(S) 与 bit1(~S) 必须互反，Byte1 的 bit0(C) 必须为 1
                s_bit = b0 & 0x01
                not_s_bit = (b0 >> 1) & 0x01
                c_bit = b1 & 0x01

                if s_bit == not_s_bit or c_bit != 1:
                    # 帧头错位：滑动 1 字节继续寻找合法起始位
                    idx += 1
                    continue

                b2 = rx_buffer[idx + 2]
                b3 = rx_buffer[idx + 3]
                b4 = rx_buffer[idx + 4]
                idx += 5

                # 检测到新一圈开始标志 (s_bit == 1) 且上一圈原始采样数充足
                if s_bit == 1 and raw_point_count > 120:
                    now_mono = time.monotonic()
                    actual_scan_time = now_mono - last_cycle_mono
                    last_cycle_mono = now_mono

                    self._publish_laserscan(
                        ranges_out, intensities_out, scan_start_stamp, actual_scan_time
                    )

                    # 每 5 秒打印一次实测最远距离诊断日志，便于判断是物理遮挡/倾角还是算法问题
                    if now_mono - self._last_stat_mono >= 5.0:
                        self._last_stat_mono = now_mono
                        valid_r = [r for r in ranges_out if math.isfinite(r)]
                        if valid_r:
                            gt2 = sum(1 for r in valid_r if r > 2.0)
                            self.get_logger().info(
                                f'[量程诊断] 扇区有效点={len(valid_r)}/{self.out_slots}, '
                                f'最近={min(valid_r):.2f}m, 最远={max(valid_r):.2f}m, >2m点数={gt2}'
                            )
                        else:
                            self.get_logger().warn('[量程诊断] 当前扇区无有效回波点')

                    # 重置新一圈容器
                    ranges_out = [float('inf')] * self.out_slots
                    intensities_out = [0.0] * self.out_slots
                    scan_start_stamp = self.get_clock().now().to_msg()
                    raw_point_count = 0

                # 提取信号质量、角度与距离
                quality = float(b0 >> 2)
                raw_angle = (b2 << 8) | b1
                angle_deg = (raw_angle >> 1) / 64.0

                raw_dist = (b4 << 8) | b3
                distance_m = raw_dist / 4000.0
                raw_point_count += 1

                # 有效范围与信号过滤
                if 0.15 <= distance_m <= 12.0 and quality > 0:
                    # 思岚顺时针转为 ROS 逆时针 (REP-103)
                    ros_angle_deg = (360.0 - angle_deg) % 360.0
                    if self.fov_half_deg < 179.9:
                        # 归一化到 [-180, 180)，非前方扇区在驱动层直接屏蔽，不占下游与 RViz2 算力
                        signed_deg = (ros_angle_deg + 180.0) % 360.0 - 180.0
                        if abs(signed_deg) > self.fov_half_deg:
                            continue
                        slot_idx = int(round(signed_deg / self.ANGLE_STEP_DEG)) + self.half_slots
                        if not (0 <= slot_idx < self.out_slots):
                            continue
                    else:
                        slot_idx = int(round(ros_angle_deg * 2.0)) % self.NUM_SLOTS

                    # 若同一 0.5° 槽位落入多个采样点，保留距离更近的点（防止远端背景穿透遮挡）
                    if distance_m < ranges_out[slot_idx]:
                        ranges_out[slot_idx] = distance_m
                        intensities_out[slot_idx] = quality

            # 清理已消费的字节，防止缓冲区无限增长
            if idx > 0:
                del rx_buffer[:idx]
            if len(rx_buffer) > 4096:
                # 极端异常情况下的防积压保护
                rx_buffer.clear()

    def _publish_laserscan(self, ranges_out, intensities_out, stamp, scan_time: float):
        """封装标准 LaserScan 消息（扇区裁剪模式为 [-fov, +fov]，全圈模式为 [0, 2π)）"""
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id

        step_rad = math.radians(self.ANGLE_STEP_DEG)
        if self.fov_half_deg < 179.9:
            msg.angle_min = -self.half_slots * step_rad
            msg.angle_max = self.half_slots * step_rad
        else:
            msg.angle_min = 0.0
            msg.angle_max = 2.0 * math.pi - step_rad
        msg.angle_increment = step_rad
        msg.scan_time = float(scan_time) if 0.05 <= scan_time <= 0.5 else 0.15
        msg.time_increment = msg.scan_time / float(self.NUM_SLOTS)
        msg.range_min = 0.15
        msg.range_max = 12.0

        msg.ranges = ranges_out
        msg.intensities = intensities_out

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