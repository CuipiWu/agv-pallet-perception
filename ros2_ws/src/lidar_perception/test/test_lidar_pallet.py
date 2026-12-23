"""Unit tests for no-ROI 14-16-14 / 100cm 2D lidar pallet detector."""
import math

import numpy as np

from lidar_perception.lidar_pallet_node import detect_pallet


def _simulate_scan_points(
    center_x: float,
    center_y: float,
    yaw_deg: float,
    left_leg: float = 0.14,
    mid_leg: float = 0.16,
    right_leg: float = 0.14,
    total_len: float = 1.00,
    extra_segments=None,
    angle_step_deg: float = 0.5,
):
    """Simulate ordered [0, 2*pi) RPLIDAR scan points hitting a pallet + clutter."""
    gap = 0.5 * (total_len - left_leg - mid_leg - right_leg)
    # Local t along front face from left (-0.5) to right (+0.5)
    t_left = (-0.5 * total_len, -0.5 * total_len + left_leg)
    t_mid = (t_left[1] + gap, t_left[1] + gap + mid_leg)
    t_right = (t_mid[1] + gap, 0.5 * total_len)

    # Direction vector d (left->right): yaw=0 => (0, -1), yaw>0 => right end farther (+x)
    rad = math.radians(yaw_deg)
    d = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float64)
    center = np.array([center_x, center_y], dtype=np.float64)

    segments = []
    for a, b in (t_left, t_mid, t_right):
        segments.append((center + a * d, center + b * d))
    if extra_segments:
        segments.extend(extra_segments)

    # Ray-cast at 0.5 deg steps from 0 to 360 deg (matching my_rplidar_driver4k)
    pts = []
    for k in range(int(round(360.0 / angle_step_deg))):
        ang = math.radians(k * angle_step_deg)
        ray = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
        best_r = None
        for p0, p1 in segments:
            # Solve r * ray = p0 + u * (p1 - p0), r > 0, 0 <= u <= 1
            seg = p1 - p0
            det = ray[0] * (-seg[1]) - ray[1] * (-seg[0])
            if abs(det) < 1e-9:
                continue
            r = (p0[0] * (-seg[1]) - p0[1] * (-seg[0])) / det
            u = (ray[0] * p0[1] - ray[1] * p0[0]) / det
            if r > 0.1 and 0.0 <= u <= 1.0:
                if best_r is None or r < best_r:
                    best_r = r
        if best_r is not None:
            pts.append(best_r * ray)
    return np.asarray(pts, dtype=np.float64)


def test_detect_pallet_across_zero_seam_with_clutter():
    """Verify 0/360 deg seam merge and no-ROI detection at 1.45m with clutter."""
    # Add background wall behind pallet + side box clutter
    clutter = [
        (np.array([2.8, -1.5]), np.array([2.8, 1.5])),
        (np.array([1.2, 1.1]), np.array([1.2, 1.35])),
    ]
    pts = _simulate_scan_points(center_x=1.45, center_y=0.0, yaw_deg=0.0, extra_segments=clutter)
    res = detect_pallet(pts)

    assert res is not None
    assert abs(res["center_x_m"] - 1.45) < 0.015
    assert abs(res["center_y_m"] - 0.0) < 0.02
    assert abs(res["yaw_deg"]) < 1.5
    assert abs(res["measured_len_m"] - 1.00) < 0.04


def test_detect_angled_pallet_no_roi():
    """Verify angled pallet (+12 deg yaw) detection without ROI."""
    pts = _simulate_scan_points(center_x=1.60, center_y=-0.25, yaw_deg=12.0)
    res = detect_pallet(pts)

    assert res is not None
    assert abs(res["center_x_m"] - 1.60) < 0.02
    assert abs(res["center_y_m"] - (-0.25)) < 0.02
    assert abs(res["yaw_deg"] - 12.0) < 1.5


def test_reject_non_pallet_solid_wall_and_wrong_widths():
    """Verify solid wall and mismatched leg widths are rejected without ROI."""
    # 1. Solid 1.0m board (no fork holes)
    wall_pts = _simulate_scan_points(
        center_x=1.5,
        center_y=0.0,
        yaw_deg=0.0,
        left_leg=0.33,
        mid_leg=0.34,
        right_leg=0.33,
        total_len=1.00,
    )
    assert detect_pallet(wall_pts) is None

    # 2. Wrong leg widths (25cm - 12.5cm - 25cm - 12.5cm - 25cm)
    wrong_pts = _simulate_scan_points(
        center_x=1.5,
        center_y=0.0,
        yaw_deg=0.0,
        left_leg=0.25,
        mid_leg=0.25,
        right_leg=0.25,
        total_len=1.00,
    )
    assert detect_pallet(wrong_pts) is None


def test_long_range_detection_at_4_5m_and_7m():
    """Verify distance-adaptive clustering & tolerances work at 4.5m and 7.0m (0.5 deg step)."""
    for dist in (4.5, 7.0):
        clutter = [(np.array([dist + 2.0, -2.5]), np.array([dist + 2.0, 2.5]))]
        pts = _simulate_scan_points(
            center_x=dist, center_y=0.2, yaw_deg=5.0, extra_segments=clutter
        )
        res = detect_pallet(pts)
        assert res is not None, f"Failed to detect pallet at {dist}m"
        assert abs(res["center_x_m"] - dist) < 0.05
        assert abs(res["center_y_m"] - 0.2) < 0.06
        assert abs(res["yaw_deg"] - 5.0) < 3.0
