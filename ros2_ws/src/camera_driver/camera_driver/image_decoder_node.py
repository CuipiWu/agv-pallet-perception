"""JPEG 压缩图像解码节点：订阅 CompressedImage，解码后发布 raw Image 供 rviz2 显示。"""

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage, Image


class ImageDecoderNode(Node):
    def __init__(self):
        super().__init__("image_decoder_node")

        self.declare_parameter("compressed_topic", "/camera/image_raw/compressed")
        self.declare_parameter("output_topic", "/camera/image_decoded")

        compressed_topic = self.get_parameter("compressed_topic").value
        output_topic = self.get_parameter("output_topic").value

        self.bridge = CvBridge()

        # 发布 raw Image 用 RELIABLE（默认深度 10），兼容 rviz2 与 topic hz 的 RELIABLE 订阅端
        self.publisher = self.create_publisher(Image, output_topic, 10)

        # 订阅压缩图像：用 RELIABLE，与驱动发布端一致，避免丢帧
        self.subscription = self.create_subscription(
            CompressedImage,
            compressed_topic,
            self.callback,
            10,
        )
        self.get_logger().info(
            f"解码节点已启动：订阅 {compressed_topic} -> 发布 {output_topic}"
        )

    def callback(self, msg: CompressedImage):
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                self.get_logger().warn("JPEG 解码失败，丢弃该帧")
                return
            out_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            out_msg.header = msg.header
            self.publisher.publish(out_msg)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"解码异常：{exc}")


def main():
    rclpy.init()
    node = ImageDecoderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
