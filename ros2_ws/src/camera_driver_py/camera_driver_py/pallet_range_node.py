#!/usr/bin/env python3
"""单目测距节点:订阅检测节点的结果,用 PnP 解算托盘相对相机的位姿。

输入:
  /pallet/detections       检测节点发布的 JSON(含去畸变后的 12 个关键点 kp_rect 与置信度)
  /camera/camera_info      标定参数(取 K;关键点已是去畸变坐标,故畸变系数按 0 处理)
  /camera/image_annotated  已画好框的图像,用来叠加测距结果
输出:
  /pallet/range            JSON:每个托盘的距离、深度、横向偏移、方位角、偏转角、重投影误差等
  /camera/image_range      在 image_annotated 上叠加距离/角度文字

托盘正面 3D 模型(单位 m,原点=正面外轮廓中心,x 向右,y 向下,面内 z=0):
  kp0-3   外轮廓 左上/右上/右下/左下         长 pallet_length × 高 pallet_height
  kp4-7   左叉孔 左上/右上/右下/左下
  kp8-11  右叉孔 左上/右上/右下/左下         孔 hole_length × hole_height,孔底边与托盘底边齐平
  孔的水平位置由 hole_margin_cm(孔外侧边到托盘边的距离)决定;
  默认 -1 = 按"边距=中间腿宽"三段等距估算,**请用实测值替换**。

角度约定:
  distance_m  相机光心到正面中心的直线距离
  depth_m     沿光轴的深度
  lateral_m   正面中心的横向偏移(右为正)
  bearing_deg 方位角 = atan2(x, z),目标在相机右侧为正
  yaw_deg     托盘正面相对相机的偏转角;0 = 正对相机,**正 = 托盘右侧远离相机**
"""
import json
import math
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from scipy.optimize import least_squares

try:
    from camera_driver_py.floor_geometry import (
        FLOOR_KP_IDS,
        ground_yaw,
        load_calib,
        pixels_to_floor,
    )
except ImportError:          # 脱离 ROS 包单独测试时
    from floor_geometry import FLOOR_KP_IDS, ground_yaw, load_calib, pixels_to_floor





# 相对本文件定位仓库根目录的 config/（不依赖当前工作目录）
CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"


# ----------------------------------------------------------------- 3D 模型
def build_model_points(length_cm=100.0, height_cm=13.0, hole_len_cm=28.0,
                       hole_h_cm=10.0, hole_margin_cm=-1.0):
    """返回 (12,3) 的正面关键点 3D 坐标,单位 m。"""
    L, H = length_cm / 100.0, height_cm / 100.0
    hl, hh = hole_len_cm / 100.0, hole_h_cm / 100.0
    if hole_margin_cm is None or hole_margin_cm < 0:
        margin = (L - 2 * hl) / 3.0          # 三段等距:边距 = 中间腿宽
    else:
        margin = hole_margin_cm / 100.0
    if margin < 0 or 2 * margin + 2 * hl > L + 1e-9:
        raise ValueError("孔的尺寸与边距超出托盘长度,请检查参数")
    top, bot = -H / 2, H / 2
    hole_top = bot - hh
    xl0, xl1 = -L / 2 + margin, -L / 2 + margin + hl
    xr1, xr0 = L / 2 - margin, L / 2 - margin - hl
    pts = [
        (-L / 2, top), (L / 2, top), (L / 2, bot), (-L / 2, bot),
        (xl0, hole_top), (xl1, hole_top), (xl1, bot), (xl0, bot),
        (xr0, hole_top), (xr1, hole_top), (xr1, bot), (xr0, bot),
    ]
    return np.array([(x, y, 0.0) for x, y in pts], dtype=np.float64)


# ----------------------------------------------------------------- PnP
def solve_pose(kp_xy, kp_conf, K, model_pts, kp_thr=0.5, min_points=4):
    """kp_xy: (12,2) 去畸变像素坐标;kp_conf: (12,)。返回 dict 或 None。"""
    kp_xy = np.asarray(kp_xy, dtype=np.float64)
    kp_conf = np.asarray(kp_conf, dtype=np.float64)
    use = np.where(kp_conf >= kp_thr)[0]
    if len(use) < min_points:
        return None
    obj = model_pts[use]
    img = kp_xy[use].reshape(-1, 1, 2)
    # 3D 点不能共线
    c = obj[:, :2] - obj[:, :2].mean(axis=0)
    if np.linalg.svd(c, compute_uv=False)[-1] < 1e-6:
        return None
    dist0 = np.zeros(5)
    try:
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            obj, img, K, dist0, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    best = None
    for rv, tv, e in zip(rvecs, tvecs, np.asarray(errs).reshape(-1)):
        R, _ = cv2.Rodrigues(rv)
        t = tv.reshape(3)
        n_out = -R[:, 2]                       # 正面朝外的法线
        if t[2] <= 0 or float(np.dot(n_out, -t)) <= 0:   # 在相机后面或背朝相机
            continue
        if best is None or e < best[2]:
            best = (rv, tv, float(e))
    if best is None:
        return None
    rv, tv = best[0], best[1]
    try:  # 用全部可信点再精修
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist0, rv.copy(), tv.copy())
    except cv2.error:
        pass
    R, _ = cv2.Rodrigues(rv)
    t = tv.reshape(3)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, dist0)
    rep = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    yaw = math.degrees(math.atan2(-R[0, 2], R[2, 2]))
    centers = {}
    for name, ids in (("hole_left", [4, 5, 6, 7]), ("hole_right", [8, 9, 10, 11])):
        c3 = model_pts[ids].mean(axis=0)
        p = R @ c3 + t
        centers[name] = [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)]
    return {
        "distance_m": float(np.linalg.norm(t)),
        "depth_m": float(t[2]),
        "lateral_m": float(t[0]),
        "bearing_deg": math.degrees(math.atan2(t[0], t[2])),
        "yaw_deg": yaw,
        "reproj_rms_px": rep,
        "n_points": int(len(use)),
        "points_used": [int(i) for i in use],
        "hole_centers_cam_m": centers,
        "t_cam_m": [float(v) for v in t],
        "bottom_center_cam_m": [float(v) for v in (R @ np.array([0.0, model_pts[2, 1], 0.0]) + t)],
    }

def solve_pose_3dof(kp_xy, kp_conf, K, model_pts, Rf, tf, kp_thr=0.5, min_points=4):
    """地面约束 3-DoF 联合优化：直接求解托盘底边中心 (X_f, Y_f) 与偏转角 psi。"""
    kp_xy = np.asarray(kp_xy, dtype=np.float64)
    kp_conf = np.asarray(kp_conf, dtype=np.float64)
    use = np.where(kp_conf >= kp_thr)[0]
    if len(use) < min_points:
        return None

    # ---------- 1. 生成初值 (X0, Y0, psi0) ----------
    # 优先用落地的 6 个点反投影到地面直接算初值，非常快且准
    gnd_ids = [i for i in FLOOR_KP_IDS if kp_conf[i] >= kp_thr]
    if len(gnd_ids) >= 2:
        g_pts = pixels_to_floor(kp_xy[gnd_ids], K, Rf, tf)
        valid = ~np.isnan(g_pts).any(axis=1)
        g_pts = g_pts[valid]
    else:
        g_pts = np.empty((0, 2))

    if len(g_pts) >= 2:
        x0, y0 = g_pts.mean(axis=0)
        # 用左右两端点向量定初始朝向，避免 SVD 180° 翻转
        d0 = g_pts[-1] - g_pts[0]
        psi0 = math.atan2(d0[1], d0[0])
    else:
        # 兜底：地面点不足时，先用原 PnP 算个初值再投影到地面
        pnp = solve_pose(kp_xy, kp_conf, K, model_pts, kp_thr, min_points)
        if pnp is None:
            return None
        pf0 = Rf.T @ (np.array(pnp["bottom_center_cam_m"]) - tf)
        x0, y0, psi0 = float(pf0[0]), float(pf0[1]), 0.0

    # ---------- 2. 定义重投影残差函数 ----------
    y_bot = float(model_pts[2, 1])           # H / 2
    xm = model_pts[use, 0]                   # 选中的模型点 x
    zm = y_bot - model_pts[use, 1]           # 选中的模型点离地高度 (>=0)
    obs = kp_xy[use]                         # (N, 2) 观测像素
    w = np.sqrt(kp_conf[use])[:, None]       # 置信度权重

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def residuals(params):
        xf, yf, psi = params
        c, s = math.cos(psi), math.sin(psi)
        # 模型点 -> 地面系 (N, 3)
        Pf = np.column_stack([xf + xm * c, yf + xm * s, zm])
        # 地面系 -> 相机系 (N, 3)
        Pc = Pf @ Rf.T + tf
        zc = np.maximum(Pc[:, 2], 1e-3)
        u_pred = fx * (Pc[:, 0] / zc) + cx
        v_pred = fy * (Pc[:, 1] / zc) + cy
        err = np.column_stack([u_pred, v_pred]) - obs
        return (err * w).ravel()

    # ---------- 3. 非线性最小二乘求解 (Huber 核抗离群点) ----------
    sol = least_squares(
        residuals,
        x0=[x0, y0, psi0],
        method="trf",
        loss="huber",
        f_scale=2.0,          # 超过 2px 的点按线性惩罚，防单个歪点拉偏整体
        max_nfev=50,
    )
    xf, yf, psi = [float(v) for v in sol.x]

    # ---------- 4. 整理输出 (与原 solve_pose 字段对齐) ----------
    c, s = math.cos(psi), math.sin(psi)
    # 计算未加权的真实重投影 RMS (px)
    Pf_use = np.column_stack([xf + xm * c, yf + xm * s, zm])
    Pc_use = Pf_use @ Rf.T + tf
    zc_use = np.maximum(Pc_use[:, 2], 1e-3)
    u_p = fx * (Pc_use[:, 0] / zc_use) + cx
    v_p = fy * (Pc_use[:, 1] / zc_use) + cy
    rep = float(np.sqrt(np.mean((u_p - obs[:, 0]) ** 2 + (v_p - obs[:, 1]) ** 2)))

    # 托盘正面中心 (0, 0, 0) -> 地面系 (xf, yf, H/2) -> 相机系
    t_cam = Rf @ np.array([xf, yf, y_bot]) + tf
    bot_cam = Rf @ np.array([xf, yf, 0.0]) + tf

    # 相对地砖横向缝隙的角度 (deg)
    yaw_tile_deg = math.degrees(math.atan2(s, c))

    # 相对相机的偏转角 (deg)，保持原定义：0=正对相机，正=右端远离相机
    a = Rf.T @ np.array([0.0, 0.0, 1.0])
    b = Rf.T @ np.array([1.0, 0.0, 0.0])
    f_vec = a[:2] / np.linalg.norm(a[:2])
    l_vec = b[:2] / np.linalg.norm(b[:2])
    d_vec = np.array([c, s])
    yaw_cam_deg = math.degrees(math.atan2(d_vec @ f_vec, d_vec @ l_vec))

    # 两个叉孔中心在相机系下的 3D 坐标
    centers = {}
    for name, ids in (("hole_left", [4, 5, 6, 7]), ("hole_right", [8, 9, 10, 11])):
        c3 = model_pts[ids].mean(axis=0)
        pf_h = np.array([xf + c3[0] * c, yf + c3[0] * s, y_bot - c3[1]])
        p_h = Rf @ pf_h + tf
        centers[name] = [round(float(p_h[0]), 4), round(float(p_h[1]), 4), round(float(p_h[2]), 4)]

    return {
        "distance_m": float(np.linalg.norm(t_cam)),
        "depth_m": float(t_cam[2]),
        "lateral_m": float(t_cam[0]),
        "bearing_deg": math.degrees(math.atan2(t_cam[0], t_cam[2])),
        "yaw_deg": yaw_cam_deg,          # 相对相机
        "yaw_tile_deg": yaw_tile_deg,    # 相对地砖横向缝隙
        "floor_xy_m": [xf, yf],          # 托盘底边中心在地砖系的 (X, Y)
        "reproj_rms_px": rep,
        "n_points": int(len(use)),
        "points_used": [int(i) for i in use],
        "hole_centers_cam_m": centers,
        "t_cam_m": [float(v) for v in t_cam],
        "bottom_center_cam_m": [float(v) for v in bot_cam],
    }



def pallet_ground_yaw(kp, kc, K, Rf, tf, kp_thr=0.5, min_pts=3, resid_warn_cm=3.0):
    """用落地的 6 个点在地面上拟合直线求偏转角。返回 (yaw, 残差最大值cm, 实际使用点数) 或 (None,None,0)。
    某点残差超过 resid_warn_cm 且剩余点数够时, 丢弃最差的一个点重算一次。"""
    ids = [i for i in FLOOR_KP_IDS if kc[i] >= kp_thr]
    if len(ids) < min_pts:
        return None, None, 0
    y, resid, _ = ground_yaw(np.asarray(kp)[ids], K, Rf, tf)
    if y is None:
        return None, None, 0
    if resid.max() > resid_warn_cm and len(ids) - 1 >= min_pts:
        ids.pop(int(np.argmax(resid)))
        y2, r2, _ = ground_yaw(np.asarray(kp)[ids], K, Rf, tf)
        if y2 is not None:
            y, resid = y2, r2
    return float(y), float(resid.max()), len(ids)


def fuse_yaw(y_pnp, y_gnd, w_ground=0.7, diff_warn=5.0):
    """返回 (yaw, source, diff, inconsistent)。"""
    if y_gnd is None:
        return y_pnp, "pnp", None, False
    diff = y_pnp - y_gnd
    if abs(diff) > diff_warn:
        return y_gnd, "ground(pnp_disagrees)", diff, True
    return w_ground * y_gnd + (1 - w_ground) * y_pnp, "fused", diff, False


class YawSmoother:
    """对每个托盘的偏转角做最近 n 帧中值滤波; 按 (深度, 横向) 位置就近关联同一托盘。"""

    def __init__(self, n=5, gate_m=0.4, max_age=10):
        self.n, self.gate, self.max_age = max(1, n), gate_m, max_age
        self.tracks, self.frame = [], 0

    def begin_frame(self):
        self.frame += 1
        self.tracks = [t for t in self.tracks if self.frame - t["last"] <= self.max_age]

    def update(self, depth, lateral, yaw):
        best, bd = None, self.gate
        for t in self.tracks:
            if t["last"] == self.frame:
                continue
            d = math.hypot(t["pos"][0] - depth, t["pos"][1] - lateral)
            if d < bd:
                best, bd = t, d
        if best is None:
            best = {"pos": (depth, lateral), "hist": [], "last": self.frame}
            self.tracks.append(best)
        best["pos"], best["last"] = (depth, lateral), self.frame
        best["hist"] = (best["hist"] + [yaw])[-self.n:]
        return float(np.median(best["hist"]))


def add_yaw_fields(res, kp, kc, K, floor, smoother, kp_thr, w_ground, diff_warn,
                   max_range, floor_tol, resid_warn):
    """在 solve_pose 的结果 res 上补充偏转角相关字段(PnP / 地面 / 融合 / 平滑 / 可靠性)。"""
    y_pnp = res["yaw_deg"]
    y_g, resid, n_g, on_floor = None, None, 0, None
    if floor is not None:
        Rf, tf = floor["Rf"], floor["tf"]
        pf = Rf.T @ (np.array(res["bottom_center_cam_m"]) - tf)   # 底边中点在地面系的高度
        res["bottom_height_m"] = float(pf[2])
        on_floor = bool(abs(pf[2]) <= floor_tol)
        if on_floor:
            y_g, resid, n_g = pallet_ground_yaw(kp, kc, K, Rf, tf, kp_thr, 3, resid_warn)
    yaw, src, diff, inc = fuse_yaw(y_pnp, y_g, w_ground, diff_warn)
    if floor is not None and on_floor is False:
        src = "pnp(not_on_floor)"
    res.update(yaw_pnp=y_pnp, yaw_ground=y_g, yaw_diff=diff, yaw_source=src, on_floor=on_floor,
               ground_resid_cm=resid, ground_points=n_g, yaw_deg_raw=yaw)
    res["yaw_deg"] = smoother.update(res["depth_m"], res["lateral_m"], yaw)
    res["yaw_reliable"] = bool(res["depth_m"] <= max_range and not inc)
    if inc:
        res["yaw_warning"] = "yaw_pnp_ground_inconsistent"
    return res


def width_based_distance(kp_xy, kp_conf, K, length_m, kp_thr=0.5):
    """对照用:假设正对相机,Z = fx*W/像素宽度(用 kp0-kp1 与 kp3-kp2 的平均)。"""
    ws = []
    for a, b in ((0, 1), (3, 2)):
        if kp_conf[a] >= kp_thr and kp_conf[b] >= kp_thr:
            ws.append(float(np.hypot(*(np.asarray(kp_xy[a]) - np.asarray(kp_xy[b])))))
    if not ws:
        return None
    return float(K[0, 0] * length_m / np.mean(ws))


def solve_pose_with_fallback(
    kp_xy,
    kp_conf,
    K,
    model_pts,
    floor=None,
    kp_thr=0.5,
    min_points=4,
    use_floor_3dof=True,
    warn_px=3.0,
    floor_dist_diff_ratio=0.20,
):
    """联合调用 6-DoF PnP 与 3-DoF 地面约束，保留对照字段并在外参失效时自动回退 6-DoF。

    返回 (res, diag_dict)，其中 res 为最终选用的位姿 dict 或 None。
    """
    res_pnp = solve_pose(kp_xy, kp_conf, K, model_pts, kp_thr, min_points)
    res_3dof = None
    if floor is not None and use_floor_3dof:
        res_3dof = solve_pose_3dof(
            kp_xy, kp_conf, K, model_pts, floor["Rf"], floor["tf"], kp_thr, min_points
        )

    diag = {}
    if res_pnp is not None:
        diag["pnp_distance_m"] = res_pnp["distance_m"]
        diag["pnp_depth_m"] = res_pnp["depth_m"]
        diag["pnp_yaw_deg"] = res_pnp["yaw_deg"]
        diag["pnp_reproj_rms_px"] = res_pnp["reproj_rms_px"]
        if floor is not None:
            pf_bot = floor["Rf"].T @ (np.array(res_pnp["bottom_center_cam_m"]) - floor["tf"])
            diag["bottom_height_m"] = float(pf_bot[2])

    if res_3dof is not None:
        diag["floor_3dof_distance_m"] = res_3dof["distance_m"]
        diag["floor_3dof_depth_m"] = res_3dof["depth_m"]
        diag["floor_3dof_reproj_rms_px"] = res_3dof["reproj_rms_px"]

    if res_3dof is None:
        if res_pnp is None:
            return None, diag
        diag["pose_source"] = "pnp"
        diag["floor_calib_valid"] = None if floor is None else False
        return res_pnp, diag

    # 用俯仰角无关的 6-DoF PnP 校验地面外参是否仍然有效
    floor_mismatch = False
    mismatch_reason = None
    if res_3dof["depth_m"] <= 0:
        floor_mismatch = True
        mismatch_reason = "non_positive_depth"
    elif res_pnp is not None:
        pnp_good = res_pnp["reproj_rms_px"] <= max(warn_px * 2.0, 6.0)
        rep_bad = res_3dof["reproj_rms_px"] > max(
            warn_px * 2.0, res_pnp["reproj_rms_px"] * 2.5
        )
        rel_dist_diff = abs(res_3dof["distance_m"] - res_pnp["distance_m"]) / max(
            res_pnp["distance_m"], 0.1
        )
        if pnp_good and (rep_bad or rel_dist_diff > floor_dist_diff_ratio):
            floor_mismatch = True
            mismatch_reason = (
                f"reproj_3dof={res_3dof['reproj_rms_px']:.1f}px/"
                f"pnp={res_pnp['reproj_rms_px']:.1f}px,"
                f"dist_diff={rel_dist_diff * 100:.0f}%"
            )

    if floor_mismatch and res_pnp is not None:
        diag["pose_source"] = "pnp_fallback(floor_calib_mismatch)"
        diag["floor_calib_valid"] = False
        diag["floor_mismatch_reason"] = mismatch_reason
        return res_pnp, diag

    diag["pose_source"] = "3dof_ground"
    diag["floor_calib_valid"] = True
    return res_3dof, diag


# ----------------------------------------------------------------- 按时间戳配对
class Pairer:
    """图像和检测结果来自不同话题,按时间戳字符串配对,保留最近几帧。"""

    def __init__(self, keep=8):
        self.keep = keep
        self.images, self.dets = OrderedDict(), OrderedDict()

    def _trim(self, d):
        while len(d) > self.keep:
            d.popitem(last=False)

    def add_image(self, stamp, img):
        self.images[stamp] = img
        self._trim(self.images)
        return self._pop(stamp)

    def add_det(self, stamp, det):
        self.dets[stamp] = det
        self._trim(self.dets)
        return self._pop(stamp)

    def _pop(self, stamp):
        if stamp in self.images and stamp in self.dets:
            return self.images.pop(stamp), self.dets.pop(stamp)
        return None


# ----------------------------------------------------------------- 绘制
def draw_range(img, kp_rect, kp_conf, res, kp_thr=0.5):
    ok = [i for i in range(len(kp_rect)) if kp_conf[i] >= kp_thr]
    if not ok:
        return img
    x = int(min(kp_rect[i][0] for i in ok))
    y = int(max(kp_rect[i][1] for i in ok)) + 18
    lines = [f"D {res['distance_m']:.2f} m  Z {res['depth_m']:.2f} m",
             f"yaw {res['yaw_deg']:+.1f}  brg {res['bearing_deg']:+.1f}  X {res['lateral_m']:+.2f} m"]
    if res.get("yaw_ground") is not None:
        lines.append(f"yaw pnp {res['yaw_pnp']:+.1f} gnd {res['yaw_ground']:+.1f} [{res['yaw_source']}]")
    for k, text in enumerate(lines):
        org = (max(2, x), min(img.shape[0] - 6, y + 18 * k))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (org[0] - 2, org[1] - th - 3), (org[0] + tw + 2, org[1] + 4), (0, 0, 0), -1)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return img


def image_msg_to_bgr(msg):
    if msg.encoding != "bgr8":
        raise ValueError(f"只支持 bgr8,收到 {msg.encoding}")
    arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    return arr.reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3).copy()


def make_image_msg(frame, header, Image):
    msg = Image()
    msg.header = header
    msg.height, msg.width = int(frame.shape[0]), int(frame.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(frame).tobytes()
    return msg


# ----------------------------------------------------------------- 节点
def main():
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String

    class PalletRangeNode(Node):
        def __init__(self):
            super().__init__("pallet_range_node")
            d = self.declare_parameter
            d("pallet_length_cm", 100.0)
            d("pallet_height_cm", 13.0)
            d("hole_length_cm", 28.0)
            d("hole_height_cm", 10.0)
            d("hole_margin_cm", -1.0)
            d("kp_thr", 0.5)
            d("min_points", 4)
            d("reproj_warn_px", 3.0)
            d("floor_calib", str(CONFIG_DIR / "floor_calib.json"))
            d("use_floor_3dof", True)        # False 时跳过地面约束,纯用 6-DoF PnP(俯仰角变化时依然准确)
            d("floor_dist_diff_ratio", 0.20) # 3-DoF 与 6-DoF 距离偏差超过此比例时自动回退 6-DoF
            d("ground_weight", 0.7)          # 融合时地面法的权重(0=只用PnP, 1=只用地面)
            d("yaw_diff_warn_deg", 5.0)      # PnP 与地面法相差超过此值 -> 一致性告警
            d("yaw_max_range_m", 4.5)        # 超过此深度偏转角标记为不可靠
            d("floor_height_tol_m", 0.07)    # 托盘底边离地超过此值 -> 认为不在地面上, 不用地面法
            d("ground_resid_warn_cm", 3.0)
            d("yaw_median_n", 5)
            g = lambda n: self.get_parameter(n).value
            self.kp_thr, self.min_points = float(g("kp_thr")), int(g("min_points"))
            self.warn_px = float(g("reproj_warn_px"))
            self.length_m = float(g("pallet_length_cm")) / 100.0
            self.model = build_model_points(g("pallet_length_cm"), g("pallet_height_cm"),
                                            g("hole_length_cm"), g("hole_height_cm"), g("hole_margin_cm"))
            if float(g("hole_margin_cm")) < 0:
                self.get_logger().warn("hole_margin_cm 未设置,按三段等距估算孔的位置;"
                                       "请量出孔外侧边到托盘边的距离并用 -p hole_margin_cm:=xx 传入")
            self.use_floor_3dof = bool(g("use_floor_3dof"))
            self.floor_dist_diff_ratio = float(g("floor_dist_diff_ratio"))
            self._warned_floor_mismatch = False
            self.floor = None
            try:
                self.floor = load_calib(g("floor_calib"))
                self.get_logger().info(
                    f"已加载地面标定 {g('floor_calib')}: "
                    f"高 {self.floor['cam_height_m']*100:.1f}cm, "
                    f"俯仰 {self.floor.get('pitch_down_deg', float('nan')):.2f}°, "
                    f"侧倾 {self.floor.get('roll_deg', float('nan')):.2f}°, "
                    f"砖 {self.floor.get('tile_cm', '?')}cm, "
                    f"尺寸 {self.floor.get('image_size', '?')}, "
                    f"RMS {self.floor['rms_px']:.2f}px "
                    f"(use_floor_3dof={self.use_floor_3dof})"
                )
            except Exception as e:
                self.get_logger().warn(f"未加载地面标定({e}), 仅使用 6-DoF PnP")
            self.w_ground = float(g("ground_weight"))
            self.diff_warn = float(g("yaw_diff_warn_deg"))
            self.yaw_max_range = float(g("yaw_max_range_m"))
            self.floor_tol = float(g("floor_height_tol_m"))
            self.resid_warn = float(g("ground_resid_warn_cm"))
            self.smoother = YawSmoother(int(g("yaw_median_n")))
            self.K = None
            self.pairer = Pairer()
            self.Image = Image
            self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, 10)
            self.create_subscription(Image, "/camera/image_annotated", self.on_image, 10)
            self.create_subscription(String, "/pallet/detections", self.on_det, 10)
            self.pub_range = self.create_publisher(String, "/pallet/range", 10)
            self.pub_img = self.create_publisher(Image, "/camera/image_range", 10)
            self.get_logger().info("测距节点已启动,等待 /camera/camera_info 与 /pallet/detections")

        def on_info(self, m):
            if self.K is None:
                self.K = np.array(m.k, dtype=np.float64).reshape(3, 3)
                self.get_logger().info(f"收到内参 ({m.width}x{m.height}) K=\n{self.K}")
                if self.floor is not None:
                    if not np.allclose(self.floor["K"], self.K, atol=0.5):
                        self.get_logger().warn("camera_info 的 K 与标定文件里的 K 不一致, 地面标定需要重做")
                    sz = self.floor.get("image_size")
                    if sz is not None and (int(sz[0]) != int(m.width) or int(sz[1]) != int(m.height)):
                        self.get_logger().warn(
                            f"camera_info 分辨率 ({m.width}x{m.height}) 与地面标定 ({sz[0]}x{sz[1]}) 不一致"
                        )

        def on_image(self, msg):
            stamp = f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}"
            pair = self.pairer.add_image(stamp, msg)
            if pair:
                self.process(*pair)

        def on_det(self, msg):
            data = json.loads(msg.data)
            pair = self.pairer.add_det(data.get("stamp"), data)
            if pair:
                self.process(*pair)

        def process(self, img_msg, det):
                if self.K is None:
                    return
                frame = image_msg_to_bgr(img_msg)
                out = []
                self.smoother.begin_frame()
                for i, p in enumerate(det.get("pallets", [])):
                    if not p.get("rect_valid", True):
                        continue   # 没有去畸变坐标,不测距
                    kp, kc = np.array(p["kp_rect"]), np.array(p["kp_conf"])

                    # --- 改动核心：优先 3-DoF，同时保留 6-DoF 对照并在外参失效时自动回退 ---
                    res, diag = solve_pose_with_fallback(
                        kp,
                        kc,
                        self.K,
                        self.model,
                        floor=self.floor,
                        kp_thr=self.kp_thr,
                        min_points=self.min_points,
                        use_floor_3dof=self.use_floor_3dof,
                        warn_px=self.warn_px,
                        floor_dist_diff_ratio=self.floor_dist_diff_ratio,
                    )

                    item = {"id": i, "box_conf": p.get("box_conf")}
                    if res is None:
                        item["status"] = "insufficient_points"
                    else:
                        if diag.get("floor_calib_valid") is False and not self._warned_floor_mismatch:
                            self._warned_floor_mismatch = True
                            self.get_logger().warn(
                                f"检测到地面标定外参可能失效({diag.get('floor_mismatch_reason')}, "
                                f"bottom_height={diag.get('bottom_height_m', float('nan')):+.2f}m), "
                                "已自动回退至 6-DoF PnP; 请重跑 calib_floor_node 或设置 -p use_floor_3dof:=false"
                            )
                        res["yaw_deg_raw"] = res["yaw_deg"]
                        res["yaw_deg"] = self.smoother.update(res["depth_m"], res["lateral_m"], res["yaw_deg"])
                        res["yaw_source"] = diag["pose_source"]
                        res["yaw_reliable"] = bool(res["depth_m"] <= self.yaw_max_range)
                        item.update(res)
                        item.update(diag)
                        item["status"] = "ok" if res["reproj_rms_px"] <= self.warn_px else "high_reproj_error"
                        dw = width_based_distance(kp, kc, self.K, self.length_m, self.kp_thr)
                        item["distance_width_m"] = dw
                        draw_range(frame, kp, kc, res, self.kp_thr)
                    out.append(item)

                s = String()
                s.data = json.dumps({"stamp": det.get("stamp"), "pallets": out}, ensure_ascii=False)
                self.pub_range.publish(s)
                self.pub_img.publish(make_image_msg(frame, img_msg.header, self.Image))

    rclpy.init()
    node = PalletRangeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
