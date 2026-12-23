
import os
from pathlib import Path
import cv2
import yaml
import numpy as np
from cv_bridge import CvBridge
import rclpy
from sensor_msgs.msg import Image


# 相对本文件定位仓库根目录的 config/（不依赖当前工作目录）
CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"


# 打开摄像头（USB 外部相机索引是 2，自带是 0）
def open_camera(camera_index=2):
    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头，请检查设备连接或权限！")
    return cap


# 读取 ROS 2 相机标定参数
def load_camera_calibration(camera_info_path):
    with open(camera_info_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    image_width = params["image_width"]
    image_height = params["image_height"]

    camera_matrix = np.array(
        params["camera_matrix"]["data"],
        dtype=np.float64    
    ).reshape(3, 3)

    distortion_coefficients = np.array(
        params["distortion_coefficients"]["data"],
        dtype=np.float64
    )

    print("已读取相机标定文件：", camera_info_path)
    print("标定图像尺寸：", image_width, "x", image_height)
    print("相机内参矩阵：\n", camera_matrix)
    print("畸变系数：", distortion_coefficients)

    return (
        camera_matrix,
        distortion_coefficients,
        image_width,
        image_height
    )


def main():
    rclpy.init()
    # 1. 创建专门负责相机采集的节点 camera_driver_node
    node = rclpy.create_node("camera_driver_node")
    #声明摄像头索引参数
    node.declare_parameter("camera_index", 2)
    camera_index = node.get_parameter("camera_index").value

    # 【修改1：新增帧率与坐标系参数】
    # - publish_hz（浮点型，默认 30.0）：相机采集与发布频率（单位：Hz），用于控制定时器触发周期，避免裸循环空转占满 CPU
    # - frame_id（字符串，默认 "camera_optical_frame"）：图像消息的坐标系名称，写入 Image.header.frame_id，供 RViz2 与多传感器坐标变换（TF）使用
    node.declare_parameter("publish_hz", 30.0)
    node.declare_parameter("frame_id", "camera_optical_frame")
    publish_hz = float(node.get_parameter("publish_hz").value)
    if publish_hz <= 0.0:
        node.get_logger().warn(f"publish_hz 参数非法 ({publish_hz})，已自动回退为默认值 30.0 Hz")
        publish_hz = 30.0
    frame_id = str(node.get_parameter("frame_id").value)

    # 声明标定文件参数；启动文件传入的值会覆盖这里的默认值
    default_camera_info_path = str(CONFIG_DIR / "ost.yaml")
    node.declare_parameter(
        "camera_info_url",
        "file://" + default_camera_info_path
    )

    camera_info_url = node.get_parameter(
        "camera_info_url"
    ).value

    # 去掉 file:// 前缀，得到实际文件路径
    if camera_info_url.startswith("file://"):
        camera_info_path = camera_info_url[len("file://"):]
    else:
        camera_info_path = camera_info_url

    if not os.path.isfile(camera_info_path):
        raise FileNotFoundError(
            f"找不到相机标定文件：{camera_info_path}"
        )

    # 加载相机内参和畸变系数
    (
        camera_matrix,
        distortion_coefficients,
        calibration_width,
        calibration_height
    ) = load_camera_calibration(camera_info_path)

    # 2. 创建原始图像发布者，频道名为 /camera/image_raw
    raw_pub = node.create_publisher(Image, "/camera/image_raw", 10)

    # 发布去畸变后的图像，方便与原始画面对比
    rect_pub = node.create_publisher(Image, "/camera/image_rect", 10)

    bridge = CvBridge()

    cap = open_camera(camera_index)
    print("相机驱动节点已启动：正在向 /camera/image_raw 持续发布初始 frame...")
    print("去畸变后的图像将发布到 /camera/image_rect")

    # 3. 循环读取硬件画面并立即广播出去
    # 【修改2：将原来的裸 while rclpy.ok() 循环改为定时器回调 + rclpy.spin(node) 事件循环】
    # 原因：裸 while 循环不会处理 ROS 2 回调事件（参数查询/修改、服务请求等）；改用定时器后既能稳定控帧，又能正常响应 ROS 2 事件循环
    def timer_callback():
        ret, frame = cap.read()
        if not ret:
            print("警告：未读取到有效画面帧！")
            return

        # 【修改3：为图像消息补充统一时间戳与坐标系标识】
        # - stamp：通过 node.get_clock().now().to_msg() 获取当前 ROS 2 系统时间，确保 raw 与 rect 同一帧时间严格对齐，方便下游节点透传与多传感器时间同步
        # - frame_id：使用前面声明的 frame_id 参数，标明图像所属相机坐标系
        stamp = node.get_clock().now().to_msg()

        # 发布未经校正的原始图像
        img_msg = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        img_msg.header.stamp = stamp
        img_msg.header.frame_id = frame_id
        raw_pub.publish(img_msg)

        # 检查实际图像分辨率是否与标定时一致
        height, width = frame.shape[:2]

        if width != calibration_width or height != calibration_height:
            node.get_logger().error(
                f"当前图像为 {width}x{height}，"
                f"标定参数对应 {calibration_width}x{calibration_height}，"
                "暂停去畸变，请统一分辨率。"
            )
            return

        # 使用标定参数对当前帧去畸变
        rectified_frame = cv2.undistort(
            frame,
            camera_matrix,
            distortion_coefficients,
            None,
            camera_matrix
        )

        # 发布去畸变后的图像（与原始图像共用同一时间戳和 frame_id）
        rect_msg = bridge.cv2_to_imgmsg(
            rectified_frame,
            encoding="bgr8"
        )
        rect_msg.header.stamp = stamp
        rect_msg.header.frame_id = frame_id
        rect_pub.publish(rect_msg)

    # 【修改4：按 1.0 / publish_hz 周期注册定时器，并通过 rclpy.spin(node) 启动标准事件循环】
    # 参数说明：timer_period_sec = 1.0 / publish_hz（秒/帧），例如 30Hz 对应约 0.0333 秒触发一次 timer_callback
    timer_period_sec = 1.0 / publish_hz
    timer = node.create_timer(timer_period_sec, timer_callback)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 4. 退出时释放硬件与节点资源
        node.destroy_timer(timer)
        cap.release()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
