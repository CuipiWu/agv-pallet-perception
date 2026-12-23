#!/usr/bin/env python3
"""托盘相机节点:USB 相机采集 + 标定去畸变 + YOLO26 pose 关键点检测,供 RViz2 查看。

发布的话题:
  /camera/image_raw        原始图像(未校正)
  /camera/image_rect       用标定参数去畸变后的图像
  /camera/camera_info      标定参数(K、D,对应 image_raw)
  /camera/image_annotated  在去畸变图上画出 12 点连成的 3 个框(外轮廓/左孔/右孔)
  /pallet/detections       JSON 字符串:每个托盘的框置信度、12 点(原图坐标 + 去畸变坐标)

说明:
  * 模型是在**原始(带畸变)图**上训练的,所以推理用原始帧;预测出的关键点再用
    cv2.undistortPoints 转到去畸变图坐标,用于显示和以后的 PnP 测距。
  * 为避免 cv_bridge 与 numpy 2 的 ABI 冲突(ultralytics 常把 numpy 升到 2.x),
    这里不用 cv_bridge,直接手工填写 sensor_msgs/Image。

运行(先 source ROS 2 环境,不要在 venv 里):
  python3 pallet_camera_node.py
  python3 pallet_camera_node.py --ros-args -p camera_index:=2 -p conf:=0.3
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

# 相对本文件定位仓库根目录的 config/ 与权重目录（不依赖当前工作目录）
CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"
WEIGHTS_DIR = CONFIG_DIR.parent / "weights"

NK = 12
# (名称, 关键点索引, BGR 颜色)
QUADS = [
    ("outer", [0, 1, 2, 3], (0, 220, 0)),
    ("holeL", [4, 5, 6, 7], (0, 140, 255)),
    ("holeR", [8, 9, 10, 11], (255, 200, 0)),
]


# ----------------------------------------------------------------- 标定
def load_calibration(path):
    """读取 ROS 2 标定文件(ost.yaml)。返回 K(3x3)、D、宽、高、畸变模型名。"""
    with open(path, "r", encoding="utf-8") as f:
        p = yaml.safe_load(f)
    K = np.array(p["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    D = np.array(p["distortion_coefficients"]["data"], dtype=np.float64).reshape(-1)
    return K, D, int(p["image_width"]), int(p["image_height"]), str(p.get("distortion_model", "plumb_bob"))


def undistort_points(pts_xy, K, D):
    """原始图像素坐标 (N,2) -> 去畸变图像素坐标 (N,2)(新内参取 K,与 remap 一致)。"""
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.undistortPoints(pts, K, D, P=K)
    return out.reshape(-1, 2)


# ----------------------------------------------------------------- 检测后处理与绘制
def dedup_keep(bxy, bc, iou_thr):
    """按置信度从高到低,去掉与已保留框 IoU > iou_thr 的重复检测。"""
    order = sorted(range(len(bc)), key=lambda i: -float(bc[i]))
    keep = []
    for i in order:
        x0, y0, x1, y1 = [float(v) for v in bxy[i]]
        ai = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        dup = False
        for j in keep:
            u0, v0, u1, v1 = [float(v) for v in bxy[j]]
            inter = max(0.0, min(x1, u1) - max(x0, u0)) * max(0.0, min(y1, v1) - max(y0, v0))
            union = ai + max(0.0, u1 - u0) * max(0.0, v1 - v0) - inter
            if union > 0 and inter / union > iou_thr:
                dup = True
                break
        if not dup:
            keep.append(i)
    return sorted(keep)


def draw_instance(img, kxy, kconf, box_conf=None, kp_thr=0.5):
    ok = [bool(kconf[i] >= kp_thr) for i in range(len(kxy))]
    for name, idx, color in QUADS:
        pts = [(int(round(kxy[i][0])), int(round(kxy[i][1]))) for i in idx]
        if all(ok[i] for i in idx):
            cv2.polylines(img, [np.array(pts, np.int32)], True, color, 2, cv2.LINE_AA)
        else:
            for a, b in zip(range(4), [1, 2, 3, 0]):
                if ok[idx[a]] and ok[idx[b]]:
                    cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i in range(len(kxy)):
        p = (int(round(kxy[i][0])), int(round(kxy[i][1])))
        color = next(c for _, idx, c in QUADS if i in idx)
        if ok[i]:
            cv2.circle(img, p, 4, color, -1, cv2.LINE_AA)
            cv2.circle(img, p, 5, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            cv2.circle(img, p, 5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, str(i), (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
    if box_conf is not None:
        xs = [kxy[i][0] for i in range(len(kxy)) if ok[i]]
        ys = [kxy[i][1] for i in range(len(kxy)) if ok[i]]
        if xs:
            cv2.putText(img, f"pallet {box_conf:.2f}", (int(min(xs)), max(12, int(min(ys)) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def make_image_msg(frame, stamp, frame_id):
    """不依赖 cv_bridge,手工构造 bgr8 的 sensor_msgs/Image。"""
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = int(frame.shape[0]), int(frame.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(frame).tobytes()
    return msg


# ----------------------------------------------------------------- 节点
class PalletCameraNode(Node):
    def __init__(self):
        super().__init__("pallet_camera_node")
        d = self.declare_parameter
        d("camera_index", 2)
        d("publish_hz", 30.0)
        d("frame_id", "camera_optical_frame")
        d("camera_info_url", "file://" + str(CONFIG_DIR / "ost.yaml"))
        d("model_path", str(WEIGHTS_DIR / "best.pt"))
        d("device", "0")
        d("imgsz", 640)
        d("conf", 0.25)
        d("kp_thr", 0.5)
        d("dedup_iou", 0.6)
        g = lambda n: self.get_parameter(n).value

        hz = float(g("publish_hz"))
        if hz <= 0:
            self.get_logger().warn(f"publish_hz={hz} 非法,改用 30.0")
            hz = 30.0
        self.frame_id = str(g("frame_id"))
        self.conf, self.kp_thr = float(g("conf")), float(g("kp_thr"))
        self.dedup_iou, self.imgsz = float(g("dedup_iou")), int(g("imgsz"))
        dev = str(g("device"))
        self.device = int(dev) if dev.isdigit() else dev

        # 1) 标定
        url = str(g("camera_info_url"))
        calib_path = url[len("file://"):] if url.startswith("file://") else url
        if not os.path.isfile(calib_path):
            raise FileNotFoundError(f"找不到相机标定文件:{calib_path}")
        self.K, self.D, self.cw, self.ch, self.dist_model = load_calibration(calib_path)
        self.get_logger().info(f"标定文件:{calib_path}  尺寸 {self.cw}x{self.ch}")
        self.get_logger().info(f"内参 K=\n{self.K}\n畸变 D={self.D}")
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.D, None, self.K, (self.cw, self.ch), cv2.CV_16SC2)
        self.cam_info = self._make_camera_info()

        # 2) 模型
        model_path = str(g("model_path"))
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"找不到模型权重:{model_path}")
        from ultralytics import YOLO  # 延迟导入
        self.model = YOLO(model_path)
        self.model.predict(np.zeros((self.ch, self.cw, 3), np.uint8), imgsz=self.imgsz,
                           device=self.device, verbose=False)  # 预热
        self.get_logger().info(f"模型已加载:{model_path} (device={self.device})")

        # 3) 相机:按标定尺寸请求分辨率
        self.cap = cv2.VideoCapture(int(g("camera_index")), cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开摄像头,请检查设备连接或权限!")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cw)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.ch)
        aw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ah = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f"相机实际分辨率 {aw}x{ah}(标定为 {self.cw}x{self.ch})")
        self._warned_size = False

        # 4) 发布者
        self.pub_raw = self.create_publisher(Image, "/camera/image_raw", 10)
        self.pub_rect = self.create_publisher(Image, "/camera/image_rect", 10)
        self.pub_info = self.create_publisher(CameraInfo, "/camera/camera_info", 10)
        self.pub_ann = self.create_publisher(Image, "/camera/image_annotated", 10)
        self.pub_det = self.create_publisher(String, "/pallet/detections", 10)

        self._t_log, self._n_log, self._inf_ms = time.time(), 0, 0.0
        self.timer = self.create_timer(1.0 / hz, self.on_timer)
        self.get_logger().info("已启动。RViz2 里添加 Image 显示:/camera/image_annotated")

    def _make_camera_info(self):
        m = CameraInfo()
        m.header.frame_id = self.frame_id
        m.width, m.height = self.cw, self.ch
        m.distortion_model = self.dist_model
        m.d = [float(x) for x in self.D]
        m.k = [float(x) for x in self.K.reshape(-1)]
        m.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        m.p = [float(self.K[0, 0]), 0.0, float(self.K[0, 2]), 0.0,
               0.0, float(self.K[1, 1]), float(self.K[1, 2]), 0.0,
               0.0, 0.0, 1.0, 0.0]
        return m

    def on_timer(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn("未读取到有效画面帧")
            return
        stamp = self.get_clock().now().to_msg()
        self.pub_raw.publish(make_image_msg(frame, stamp, self.frame_id))
        self.cam_info.header.stamp = stamp
        self.pub_info.publish(self.cam_info)

        h, w = frame.shape[:2]
        rect = None
        if (w, h) == (self.cw, self.ch):
            rect = cv2.remap(frame, self.map1, self.map2, cv2.INTER_LINEAR)
            self.pub_rect.publish(make_image_msg(rect, stamp, self.frame_id))
        elif not self._warned_size:
            self.get_logger().error(f"当前图像 {w}x{h} 与标定 {self.cw}x{self.ch} 不一致,"
                                    "暂停去畸变(关键点按原图显示),请统一分辨率")
            self._warned_size = True

        # 推理用原始帧(训练时就是原始帧)
        t0 = time.time()
        res = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        self._inf_ms += (time.time() - t0) * 1000.0

        canvas = rect.copy() if rect is not None else frame.copy()
        dets = []
        if res.keypoints is not None and len(res.boxes):
            kxy = res.keypoints.xy.cpu().numpy()
            kc = res.keypoints.conf
            kc = kc.cpu().numpy() if kc is not None else np.ones(kxy.shape[:2])
            bxy = res.boxes.xyxy.cpu().numpy()
            bc = res.boxes.conf.cpu().numpy()
            for j in dedup_keep(bxy, bc, self.dedup_iou):
                k_raw = kxy[j]
                k_rect = undistort_points(k_raw, self.K, self.D) if rect is not None else k_raw
                draw_instance(canvas, k_rect, kc[j], float(bc[j]), self.kp_thr)
                dets.append({
                    "box_conf": round(float(bc[j]), 4),
                    "kp_conf": [round(float(c), 3) for c in kc[j]],
                    "kp_raw": [[round(float(x), 2), round(float(y), 2)] for x, y in k_raw],
                    "kp_rect": [[round(float(x), 2), round(float(y), 2)] for x, y in k_rect],
                    "rect_valid": rect is not None,
                })
        cv2.putText(canvas, f"pallets {len(dets)}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2, cv2.LINE_AA)
        self.pub_ann.publish(make_image_msg(canvas, stamp, self.frame_id))
        s = String()
        s.data = json.dumps({"stamp": f"{stamp.sec}.{stamp.nanosec:09d}", "pallets": dets}, ensure_ascii=False)
        self.pub_det.publish(s)

        self._n_log += 1
        if time.time() - self._t_log >= 3.0:
            fps = self._n_log / (time.time() - self._t_log)
            self.get_logger().info(f"处理 {fps:.1f} 帧/秒,平均推理 {self._inf_ms / self._n_log:.1f} ms,"
                                   f"当前检测 {len(dets)} 个托盘")
            self._t_log, self._n_log, self._inf_ms = time.time(), 0, 0.0

    def destroy_node(self):
        try:
            self.destroy_timer(self.timer)
            self.cap.release()
        finally:
            super().destroy_node()


def main():
    rclpy.init()
    node = PalletCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
