#!/usr/bin/env python3
"""地面几何(不依赖 ROS):地砖标定求解、反投影到地面、地面偏转角。

地面坐标系: X 向右, Y 向前, Z 向上, 原点在第一个标定角点, 单位 m。
相机坐标系: x 右, y 下, z 前(OpenCV 约定)。  p_cam = Rf @ p_floor + tf
"""
import json
import math
import numpy as np
import cv2

FLOOR_KP_IDS = [3, 7, 6, 11, 10, 2]   # 托盘底边/孔底边,落在地面上的 6 个点


def solve_floor(obj_xy_m, pix, K):
    """obj_xy_m: Nx2 地面坐标(m); pix: Nx2 去畸变像素; K: 3x3。返回 dict。"""
    obj = np.ascontiguousarray(
        np.hstack([np.asarray(obj_xy_m, float), np.zeros((len(obj_xy_m), 1))]), dtype=np.float64)
    pix = np.ascontiguousarray(pix, dtype=np.float64).reshape(-1, 2)   # 切片视图不连续, OpenCV 会报点数不符
    if len(obj) < 6:
        raise ValueError("至少需要 6 个点")
    ok, rv, tv = cv2.solvePnP(obj, pix.reshape(-1, 1, 2).copy(), K, np.zeros(5),
                              flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP 失败")
    rv, tv = cv2.solvePnPRefineLM(obj, pix.reshape(-1, 1, 2).copy(), K, np.zeros(5), rv, tv)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, np.zeros(5))
    res = np.linalg.norm(proj.reshape(-1, 2) - pix, axis=1)
    Rf, _ = cv2.Rodrigues(rv)
    tf = tv.reshape(3)
    C = -Rf.T @ tf
    fwd = Rf.T @ np.array([0, 0, 1.0])
    rgt = Rf.T @ np.array([1.0, 0, 0])
    return {
        "Rf": Rf.tolist(), "tf": tf.tolist(),
        "cam_height_m": float(C[2]),
        "pitch_down_deg": float(math.degrees(math.asin(np.clip(-fwd[2], -1, 1)))),
        "roll_deg": float(math.degrees(math.asin(np.clip(rgt[2], -1, 1)))),
        "rms_px": float(math.sqrt(np.mean(res ** 2))),
        "residuals_px": res.tolist(), "n_points": int(len(obj)),
    }


def save_calib(path, calib, K, image_size, tile_cm):
    d = dict(calib)
    d.pop("residuals_px", None)
    d["K"] = np.asarray(K).tolist()
    d["image_size"] = list(image_size)
    d["tile_cm"] = tile_cm
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


def load_calib(path):
    with open(path) as f:
        d = json.load(f)
    d["Rf"] = np.array(d["Rf"])
    d["tf"] = np.array(d["tf"])
    d["K"] = np.array(d["K"])
    return d


def pixels_to_floor(pix, K, Rf, tf):
    """像素 -> 地面 (X,Y)。射线与 Z=0 相交; 射线朝上(不与地面相交)的点返回 nan。"""
    Kinv = np.linalg.inv(K)
    C = -Rf.T @ tf
    out = []
    for u, v in np.asarray(pix, float):
        ray = Rf.T @ (Kinv @ np.array([u, v, 1.0]))
        if ray[2] >= -1e-9:
            out.append([np.nan, np.nan]); continue
        s = -C[2] / ray[2]
        out.append((C + s * ray)[:2])
    return np.array(out)


def ground_yaw(pix, K, Rf, tf):
    """pix: >=2 个落地点(像素, 左->右顺序无关)。返回 (yaw_deg, 残差cm数组, 地面点)。
    yaw=0 正对, 正值=托盘右端离相机更远。"""
    g = pixels_to_floor(pix, K, Rf, tf)
    if np.isnan(g).any() or len(g) < 2:
        return None, None, g
    c = g.mean(0)
    _, _, vt = np.linalg.svd(g - c)
    d = vt[0]
    a = Rf.T @ np.array([0, 0, 1.0]); b = Rf.T @ np.array([1.0, 0, 0])
    f = a[:2] / np.linalg.norm(a[:2]); l = b[:2] / np.linalg.norm(b[:2])
    if d @ l < 0:
        d = -d
    n = np.array([-d[1], d[0]])
    resid_cm = np.abs((g - c) @ n) * 100.0
    return math.degrees(math.atan2(d @ f, d @ l)), resid_cm, g


def draw_floor_grid(img, K, Rf, tf, tile_m, nx=(-12, 13), ny=(0, 40), color=(0, 255, 255)):
    """把标定出的地砖网格画回图上, 用来肉眼检查是否对齐砖缝。"""
    def proj(P):
        pc = (Rf @ np.asarray(P, float).T).T + tf
        ok = pc[:, 2] > 0.3
        uv = (K @ pc.T).T
        uv = uv[:, :2] / np.where(uv[:, 2:3] == 0, 1, uv[:, 2:3])
        return uv, ok
    for i in range(nx[0], nx[1]):                       # 纵向线
        P = [[i * tile_m, j * tile_m, 0] for j in range(ny[0], ny[1])]
        uv, ok = proj(P)
        for k in range(len(P) - 1):
            if ok[k] and ok[k + 1]:
                cv2.line(img, tuple(np.int32(uv[k])), tuple(np.int32(uv[k + 1])), color, 1, cv2.LINE_AA)
    for j in range(ny[0], ny[1]):                       # 横向线
        P = [[i * tile_m, j * tile_m, 0] for i in range(nx[0], nx[1])]
        uv, ok = proj(P)
        for k in range(len(P) - 1):
            if ok[k] and ok[k + 1]:
                cv2.line(img, tuple(np.int32(uv[k])), tuple(np.int32(uv[k + 1])), color, 1, cv2.LINE_AA)
    return img
