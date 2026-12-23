#!/usr/bin/env python3
"""地砖标定节点: 订阅去畸变图像, 在窗口里点地砖角点, 求地面相对相机的位姿并保存。

用法:
  ros2 run camera_driver_py calib_floor_node --ros-args -p tile_cm:=21.0 -p cols:=6 -p rows:=5 -p step:=3

点击规则(重要):
  在图上找一块地砖角点网格, 每隔 `step` 个砖取一个角点, 共 cols 列 × rows 行。
  从【离相机最近、最左】的角点开始, 先向右点完这一行, 再换到更远的一行, 依次点完。
  (第 n 个点 -> 列 i=n%cols, 行 j=n//cols, 物理坐标 (i*step*tile, j*step*tile))
  点不清的角点按 s 跳过(序号照常前进)。

按键: 空格=冻结/解冻画面  左键=点  u=撤销  s=跳过  c=计算  x=删除误差最大的点并重算
      w=保存  q=退出
"""
import json
from pathlib import Path
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo

from camera_driver_py.floor_geometry import solve_floor, save_calib, draw_floor_grid

# 相对本文件定位仓库根目录的 config/（不依赖当前工作目录）
CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"

WIN = "floor_calib"


def msg_to_bgr(m):
    a = np.frombuffer(bytes(m.data), np.uint8)
    if m.encoding in ("bgr8", "rgb8"):
        a = a.reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        return a.copy() if m.encoding == "bgr8" else cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    raise RuntimeError(f"不支持的编码 {m.encoding}")


class FloorCalib(Node):
    def __init__(self):
        super().__init__("calib_floor_node")
        self.declare_parameter("image_topic", "/camera/image_rect")
        self.declare_parameter("info_topic", "/camera/camera_info")
        self.declare_parameter("tile_cm", 20.5)
        self.declare_parameter("cols", 6)
        self.declare_parameter("rows", 5)
        self.declare_parameter("step", 3)
        self.declare_parameter("out", str(CONFIG_DIR / "floor_calib.json"))
        g = self.get_parameter
        self.tile = float(g("tile_cm").value) / 100.0
        self.cols, self.rows, self.step = int(g("cols").value), int(g("rows").value), int(g("step").value)
        self.out = g("out").value
        self.K = None
        self.frame = None
        self.frozen = None
        self.pts = []            # (i, j, u, v)
        self.n = 0               # 下一个要点的序号
        self.calib = None
        self.mouse = (0, 0)
        self.create_subscription(Image, g("image_topic").value, self.on_img, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, g("info_topic").value, self.on_info, 10)
        cv2.namedWindow(WIN)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.get_logger().info(__doc__)

    def on_info(self, m):
        self.K = np.array(m.k, float).reshape(3, 3)

    def on_img(self, m):
        try:
            self.frame = msg_to_bgr(m)
        except Exception as e:
            self.get_logger().error(str(e))

    def cur(self):
        return self.frozen if self.frozen is not None else self.frame

    def idx(self, n):
        return n % self.cols, n // self.cols

    def on_mouse(self, ev, x, y, flags, _):
        self.mouse = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN and self.cur() is not None:
            if self.frozen is None:
                self.frozen = self.frame.copy()       # 点击时自动冻结
            if self.n >= self.cols * self.rows:
                self.get_logger().warn("已点满, 按 c 计算")
                return
            for (_, _, px, py) in self.pts:
                if (px - x) ** 2 + (py - y) ** 2 < 9:      # 3px 内视为重复点击
                    self.get_logger().warn("这个位置已经点过了, 忽略(要跳过请按 s)")
                    return
            i, j = self.idx(self.n)
            self.pts.append((i, j, float(x), float(y)))
            self.n += 1
            self.calib = None

    def compute(self):
        if self.K is None:
            self.get_logger().error("还没收到 camera_info"); return
        if len(self.pts) < 6:
            self.get_logger().error("至少 6 个点"); return
        a = np.array(self.pts)
        obj = np.c_[a[:, 0], a[:, 1]] * self.step * self.tile
        try:
            self.calib = solve_floor(obj, a[:, 2:4], self.K)
        except Exception as e:
            self.get_logger().error(str(e)); return
        c = self.calib
        self.get_logger().info(
            f"点数 {c['n_points']}  RMS {c['rms_px']:.3f}px  相机离地 {c['cam_height_m']*100:.1f}cm  "
            f"俯仰(向下) {c['pitch_down_deg']:.2f}°  侧倾 {c['roll_deg']:.2f}°")
        if c["cam_height_m"] <= 0:
            self.get_logger().error("相机在地面以下: 点击顺序/方向反了(应从近左开始, 先向右再向远)")
        elif c["rms_px"] > 1.5:
            self.get_logger().warn("RMS>1.5px: 有点点歪或砖数错了, 按 x 删最差点")

    def drop_worst(self):
        if self.calib is None:
            self.compute()
        if self.calib is None or len(self.pts) <= 6:
            return
        w = int(np.argmax(self.calib["residuals_px"]))
        self.get_logger().info(f"删除第 {w} 个点(误差 {self.calib['residuals_px'][w]:.2f}px)")
        self.pts.pop(w)
        self.compute()

    def save(self):
        if self.calib is None:
            self.compute()
        if self.calib is None:
            return
        h, w = self.cur().shape[:2]
        save_calib(self.out, self.calib, self.K, (w, h), self.tile * 100)
        self.get_logger().info(f"已保存 {self.out}")

    def render(self):
        img = self.cur()
        if img is None:
            return None
        v = img.copy()
        if self.calib is not None:
            draw_floor_grid(v, self.K, np.array(self.calib["Rf"]), np.array(self.calib["tf"]), self.tile)
        res = self.calib["residuals_px"] if self.calib else None
        for k, (i, j, x, y) in enumerate(self.pts):
            col = (0, 0, 255) if (res is not None and res[k] > 1.5) else (0, 255, 0)
            cv2.circle(v, (int(x), int(y)), 4, col, -1)
            cv2.putText(v, f"{i},{j}", (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        if self.n < self.cols * self.rows:
            i, j = self.idx(self.n)
            msg = f"next #{self.n}: col {i}/{self.cols-1} row {j}/{self.rows-1}  (s=skip)"
        else:
            msg = "all clicked: press c"
        cv2.putText(v, msg, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if self.calib:
            c = self.calib
            cv2.putText(v, f"RMS {c['rms_px']:.2f}px h {c['cam_height_m']*100:.0f}cm pitch {c['pitch_down_deg']:.1f} roll {c['roll_deg']:.1f}",
                        (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        # 放大镜 (6x, 右下角)
        mx, my = self.mouse
        r = 16
        x0, y0 = max(0, mx - r), max(0, my - r)
        crop = img[y0:my + r, x0:mx + r]
        if crop.size and crop.shape[0] > 4 and crop.shape[1] > 4:
            z = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
            zh, zw = z.shape[:2]
            cv2.line(z, (zw // 2, 0), (zw // 2, zh), (0, 0, 255), 1)
            cv2.line(z, (0, zh // 2), (zw, zh // 2), (0, 0, 255), 1)
            H, W = v.shape[:2]
            zh, zw = min(zh, H), min(zw, W)
            v[H - zh:, W - zw:] = z[:zh, :zw]
        return v

    def loop(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)
            v = self.render()
            if v is not None:
                cv2.imshow(WIN, v)
            k = cv2.waitKey(1) & 0xFF
            if k == 255:
                continue
            if k == ord("q"):
                break
            elif k == ord(" "):
                self.frozen = None if self.frozen is not None else (self.frame.copy() if self.frame is not None else None)
            elif k == ord("u") and self.pts:
                self.pts.pop(); self.n = max(0, self.n - 1); self.calib = None
            elif k == ord("s"):
                self.n += 1
            elif k == ord("c"):
                self.compute()
            elif k == ord("x"):
                self.drop_worst()
            elif k == ord("w"):
                self.save()
        cv2.destroyAllWindows()


def main():
    rclpy.init()
    n = FloorCalib()
    try:
        n.loop()
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
