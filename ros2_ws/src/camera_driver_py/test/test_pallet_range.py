"""Unit tests for pallet_range_node pose solvers and floor calibration fallback."""
import math

import numpy as np

from camera_driver_py.pallet_range_node import (
    build_model_points,
    solve_pose,
    solve_pose_3dof,
    solve_pose_with_fallback,
    width_based_distance,
)


def _make_floor_extrinsics(cam_height_m: float, pitch_down_deg: float):
    """Build floor-to-camera (Rf, tf) for a level-roll camera at (0, 0, h)."""
    p = math.radians(pitch_down_deg)
    # Floor frame: X right, Y forward, Z up.
    # Camera frame (OpenCV): x right, y down, z forward.
    # At pitch_down=0: x_c = X_f, y_c = -Z_f, z_c = Y_f.
    R0 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Pitch camera downward around camera x-axis by +p
    Rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(p), math.sin(p)],
            [0.0, -math.sin(p), math.cos(p)],
        ],
        dtype=np.float64,
    )
    Rf = Rx @ R0
    C_floor = np.array([0.0, 0.0, cam_height_m], dtype=np.float64)
    tf = -Rf @ C_floor
    return Rf, tf


def _project_pallet(model_pts, K, Rf, tf, xf, yf, yaw_deg=0.0):
    """Project 12 pallet keypoints from floor coordinates into rectified pixels."""
    y_bot = float(model_pts[2, 1])
    psi = math.radians(yaw_deg)
    c, s = math.cos(psi), math.sin(psi)
    xm = model_pts[:, 0]
    zm = y_bot - model_pts[:, 1]
    Pf = np.column_stack([xf + xm * c, yf + xm * s, zm])
    Pc = Pf @ Rf.T + tf
    u = K[0, 0] * (Pc[:, 0] / Pc[:, 2]) + K[0, 2]
    v = K[1, 1] * (Pc[:, 1] / Pc[:, 2]) + K[1, 2]
    t_cam_true = Rf @ np.array([xf, yf, y_bot]) + tf
    return np.column_stack([u, v]), t_cam_true


def _default_K():
    return np.array(
        [
            [600.0, 0.0, 320.0],
            [0.0, 600.0, 240.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def test_3dof_6dof_and_width_agree_when_calib_matches():
    """Verify solve_pose_3dof math matches 6-DoF PnP and ground truth."""
    K = _default_K()
    model = build_model_points(100.0, 13.0, 28.0, 10.0, -1.0)
    Rf, tf = _make_floor_extrinsics(cam_height_m=0.50, pitch_down_deg=15.0)

    kp, t_true = _project_pallet(model, K, Rf, tf, xf=0.05, yf=1.40, yaw_deg=8.0)
    kc = np.ones(12, dtype=np.float64)
    true_dist = float(np.linalg.norm(t_true))

    res_pnp = solve_pose(kp, kc, K, model)
    res_3dof = solve_pose_3dof(kp, kc, K, model, Rf, tf)
    dist_w = width_based_distance(kp, kc, K, 1.0)

    assert res_pnp is not None and res_3dof is not None and dist_w is not None
    assert abs(res_3dof["distance_m"] - true_dist) < 1e-3
    assert abs(res_pnp["distance_m"] - true_dist) < 1e-3
    assert abs(res_3dof["yaw_deg"] - 8.0) < 0.1
    assert res_3dof["reproj_rms_px"] < 1e-3

    floor = {"Rf": Rf, "tf": tf}
    res, diag = solve_pose_with_fallback(kp, kc, K, model, floor=floor)
    assert res is not None
    assert diag["pose_source"] == "3dof_ground"
    assert diag["floor_calib_valid"] is True
    assert abs(res["distance_m"] - true_dist) < 1e-3


def test_pitch_change_inflates_3dof_and_triggers_6dof_fallback():
    """Verify stale floor calib inflates 3-DoF while fallback keeps 6-DoF accurate."""
    K = _default_K()
    model = build_model_points(100.0, 13.0, 28.0, 10.0, -1.0)

    # New mount: camera moved higher & pitched less downward than stale calibration
    Rf_true, tf_true = _make_floor_extrinsics(cam_height_m=0.55, pitch_down_deg=6.0)
    Rf_stale, tf_stale = _make_floor_extrinsics(cam_height_m=0.35, pitch_down_deg=18.0)

    kp, t_true = _project_pallet(model, K, Rf_true, tf_true, xf=0.0, yf=1.40, yaw_deg=0.0)
    kc = np.ones(12, dtype=np.float64)
    true_dist = float(np.linalg.norm(t_true))  # ~1.48 m

    res_pnp = solve_pose(kp, kc, K, model)
    res_3dof_stale = solve_pose_3dof(kp, kc, K, model, Rf_stale, tf_stale)
    dist_w = width_based_distance(kp, kc, K, 1.0)

    # 6-DoF PnP and width-based distance remain pitch-invariant and accurate
    assert abs(res_pnp["distance_m"] - true_dist) < 1e-2
    assert abs(dist_w - t_true[2]) < 0.05

    # Stale 3-DoF suffers severe mismatch (high reprojection error or distance drift)
    assert res_3dof_stale is not None
    assert (
        res_3dof_stale["reproj_rms_px"] > 10.0
        or abs(res_3dof_stale["distance_m"] - true_dist) > 0.3
    )

    # Fallback automatically switches to 6-DoF PnP
    floor_stale = {"Rf": Rf_stale, "tf": tf_stale}
    res, diag = solve_pose_with_fallback(kp, kc, K, model, floor=floor_stale)
    assert res is not None
    assert diag["pose_source"] == "pnp_fallback(floor_calib_mismatch)"
    assert diag["floor_calib_valid"] is False
    assert abs(res["distance_m"] - true_dist) < 1e-2
    assert "floor_3dof_distance_m" in diag
    assert "pnp_distance_m" in diag
