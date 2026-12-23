import os
import time
from pathlib import Path
import cv2
import numpy as np
import yaml
from cv_bridge import CvBridge
import rclpy
from sensor_msgs.msg import Image


# 相对本文件定位仓库根目录的 config/（不依赖当前工作目录）
CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"


# 打开摄像头（保留 USB 外部相机索引 2）
def open_camera():
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    # cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头，请检查设备连接或权限！")
    return cap


# 读取 ROS 2 相机标定参数（内参矩阵与畸变系数）
def load_camera_calibration(camera_info_path):
    with open(camera_info_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    image_width = params["image_width"]
    image_height = params["image_height"]

    camera_matrix = np.array(
        params["camera_matrix"]["data"], dtype=np.float64
    ).reshape(3, 3)

    distortion_coefficients = np.array(
        params["distortion_coefficients"]["data"], dtype=np.float64
    )

    print("=" * 60)
    print(" 已成功读取相机标定文件：", camera_info_path)
    print(f" 标定基准尺寸：{image_width} x {image_height}")
    print(" 相机内参矩阵 (K)：\n", camera_matrix)
    print(" 畸变系数 (D)：", distortion_coefficients)
    print("=" * 60)

    return (camera_matrix, distortion_coefficients, image_width, image_height)


def main():
    rclpy.init()
    # 1. 创建专门负责去畸变图像采集与存盘的节点
    node = rclpy.create_node("camera_collector_node")

    # 声明标定文件参数路径（支持默认路径与 launch 动态传入）
    default_camera_info_path = str(CONFIG_DIR / "ost.yaml")
    node.declare_parameter(
        "camera_info_url", "file://" + default_camera_info_path
    )

    camera_info_url = node.get_parameter("camera_info_url").value

    # 去掉 file:// 前缀，得到实际物理文件路径
    if camera_info_url.startswith("file://"):
        camera_info_path = camera_info_url[len("file://") :]
    else:
        camera_info_path = camera_info_url

    if not os.path.isfile(camera_info_path):
        raise FileNotFoundError(f"找不到相机标定文件：{camera_info_path}")

    # 加载相机内参和畸变系数
    (
        camera_matrix,
        distortion_coefficients,
        calibration_width,
        calibration_height,
    ) = load_camera_calibration(camera_info_path)

    # 2. 依然保留原始图与去畸变图的发布，方便其他节点与 RViz2 观察
    raw_pub = node.create_publisher(Image, "/camera/image_raw", 10)
    rect_pub = node.create_publisher(Image, "/camera/image_rect", 10)
    bridge = CvBridge()

    # 3. 指定抓拍保存图片的存放路径（存放去畸变后的高质量训练数据）
    save_dir = "/data/project/ros2_ws/dataset_images"
    os.makedirs(save_dir, exist_ok=True)

    cap = open_camera()
    save_count = 0

    print("\n" + "=" * 60)
    print("【去畸变相机图像采集与标注数据集制作工具已就绪】")
    print(f"-> 抓拍图片保存目录: {save_dir}")
    print("-> 快捷键说明：")
    print("   【按 s 键】：保存当前帧【去畸变后的清晰图像】（Save）")
    print("   【按 q 键】：安全退出采集程序（Quit）")
    print("=" * 60 + "\n")

    try:
        while rclpy.ok():
            ret, frame = cap.read()
            if not ret:
                print("警告：未读取到有效画面帧！")
                continue

            # 发布原始画面到 /camera/image_raw
            raw_msg = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            raw_pub.publish(raw_msg)

            # 校验画面实际尺寸是否符合标定要求
            height, width = frame.shape[:2]
            if width != calibration_width or height != calibration_height:
                node.get_logger().error(
                    f"当前图像为 {width}x{height}，"
                    f"标定参数对应 {calibration_width}x{calibration_height}，"
                    "暂停去畸变，请调整相机分辨率。"
                )
                display_frame = frame
                is_rectified = False
            else:
                # 使用你的标定内参与畸变参数消除图像畸变
                rectified_frame = cv2.undistort(
                    frame,
                    camera_matrix,
                    distortion_coefficients,
                    None,
                    camera_matrix,
                )
                display_frame = rectified_frame
                is_rectified = True

                # 发布去畸变画面到 /camera/image_rect
                rect_msg = bridge.cv2_to_imgmsg(
                    rectified_frame, encoding="bgr8"
                )
                rect_pub.publish(rect_msg)

            # 复制一份用于弹窗预览（在窗口上添加操作指引与状态水印）
            preview_img = display_frame.copy()
            status_text = (
                "Rectified (Calibrated)" if is_rectified else "Raw (Uncalibrated)"
            )
            cv2.putText(
                preview_img,
                f"[{status_text}] Saved: {save_count} (Press 's' to Save)",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if is_rectified else (0, 0, 255),
                2,
            )

            # 弹出实时预览窗口
            cv2.imshow("Camera Collector", preview_img)

            # 监听按键：等待 1 毫秒
            key = cv2.waitKey(1) & 0xFF

            # 按下 's' 或 'S' 保存图片
            if key == ord("s") or key == ord("S"):
                save_count += 1
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"img_{save_count:04d}_{timestamp}.jpg"
                filepath = os.path.join(save_dir, filename)

                # 重点：保存的是无畸变图 display_frame（不带绿色文字水印的干净图像）！
                success = cv2.imwrite(filepath, display_frame)
                if success:
                    print(
                        f" [成功保存第 {save_count} 张去畸变图像]: {filename}"
                    )
                else:
                    print(f"❌ [保存失败]: 无法写入文件 {filepath}")

            # 按下 'q' 或 'Q' 退出程序
            elif key == ord("q") or key == ord("Q"):
                print("用户按下 q 键，正在退出采集程序...")
                break

    except KeyboardInterrupt:
        print("用户按下 Ctrl+C，正在退出...")

    finally:
        # 退出时释放硬件、关闭弹窗与销毁节点
        cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()