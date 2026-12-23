#!/usr/bin/env python3
"""Detect a pallet's three aligned bottom supports from a RPLIDAR LaserScan.

Input:
    /scan (sensor_msgs/msg/LaserScan)

Outputs:
    /pallet_pose (geometry_msgs/msg/PoseStamped)
    /pallet_pose_markers (visualization_msgs/msg/MarkerArray)

The reported position is the midpoint of the detected support line. The yaw is
its direction in the LaserScan frame, measured from +X using atan2(dy, dx).
"""

from itertools import combinations
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Point, PoseStamped
from visualization_msgs.msg import Marker, MarkerArray


Point2D = Tuple[float, float]


class SupportCluster:
    """A compact, approximately straight cluster in a LaserScan."""

    def __init__(self, points: np.ndarray, center: np.ndarray,
                 axis: np.ndarray, length: float, width: float,
                 linear_rms: float):
        self.points = points
        self.center = center
        self.axis = axis
        self.length = length
        self.width = width
        self.linear_rms = linear_rms


class PalletPoseNode(Node):
    def __init__(self) -> None:
        super().__init__('pallet_pose_node')

        # Topics
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('pose_topic', '/pallet_pose')
        self.declare_parameter('marker_topic', '/pallet_pose_markers')

        # LaserScan filtering. The default uses the whole scan; set a narrower
        # ROI in degrees if other objects cause false detections.
        self.declare_parameter('min_range', 0.15)
        self.declare_parameter('max_range', 6.0)
        self.declare_parameter('roi_angle_min_deg', -180.0)
        self.declare_parameter('roi_angle_max_deg', 180.0)

        # Split adjacent returns into separate objects/support fragments.
        self.declare_parameter('cluster_distance', 0.07)
        self.declare_parameter('min_cluster_points', 3)
        self.declare_parameter('max_cluster_points', 120)

        # A bottom support should look like a short, straight segment. Large
        # curved edge returns are rejected by the length/width/linearity tests.
        self.declare_parameter('min_support_length', 0.015)
        self.declare_parameter('max_support_length', 0.25)
        self.declare_parameter('max_support_width', 0.055)
        self.declare_parameter('max_cluster_line_rms', 0.025)

        # The three support centers should span about 1 metre.
        self.declare_parameter('expected_span', 1.0)
        self.declare_parameter('min_span', 0.65)
        self.declare_parameter('max_span', 1.35)
        self.declare_parameter('min_support_spacing', 0.12)
        self.declare_parameter('max_support_line_rms', 0.045)
        self.declare_parameter('max_support_line_error', 0.075)
        self.declare_parameter('max_candidates', 45)

        self.scan_topic = str(self.get_parameter('scan_topic').value)
        pose_topic = str(self.get_parameter('pose_topic').value)
        marker_topic = str(self.get_parameter('marker_topic').value)

        self.pose_pub = self.create_publisher(PoseStamped, pose_topic, 10)
        self.marker_pub = self.create_publisher(MarkerArray, marker_topic, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, self.scan_topic, self.scan_callback, qos_profile_sensor_data
        )

        self.last_warning_time = self.get_clock().now()
        self.get_logger().info(
            f'Pallet pose node started. Subscribing to {self.scan_topic}; '
            f'publishing {pose_topic} and {marker_topic}.'
        )
        self.get_logger().info(
            'Pose origin = midpoint of the three-support line; '
            'yaw = atan2(dy, dx) in the scan frame.'
        )

    def _param_float(self, name: str) -> float:
        return float(self.get_parameter(name).value)

    def _param_int(self, name: str) -> int:
        return int(self.get_parameter(name).value)

    def scan_to_points(self, scan: LaserScan) -> List[Optional[Point2D]]:
        """Convert polar scan samples into XY points, preserving scan order.

        None values preserve invalid-return gaps, preventing separate objects
        from accidentally being joined into one cluster.
        """
        min_range = self._param_float('min_range')
        max_range = self._param_float('max_range')
        angle_min = math.radians(self._param_float('roi_angle_min_deg'))
        angle_max = math.radians(self._param_float('roi_angle_max_deg'))

        points: List[Optional[Point2D]] = []
        angle = scan.angle_min

        for distance in scan.ranges:
            if (math.isfinite(distance)
                    and min_range <= distance <= max_range
                    and angle_min <= angle <= angle_max):
                x = distance * math.cos(angle)
                y = distance * math.sin(angle)
                points.append((x, y))
            else:
                points.append(None)
            angle += scan.angle_increment

        return points

    def split_clusters(self, scan_points: Sequence[Optional[Point2D]]) -> List[np.ndarray]:
        """Split returns where adjacent scan points are farther apart."""
        threshold = self._param_float('cluster_distance')
        min_points = self._param_int('min_cluster_points')
        max_points = self._param_int('max_cluster_points')

        clusters: List[np.ndarray] = []
        current: List[Point2D] = []
        previous: Optional[Point2D] = None

        def finish_cluster() -> None:
            nonlocal current
            if min_points <= len(current) <= max_points:
                clusters.append(np.asarray(current, dtype=np.float64))
            current = []

        for point in scan_points:
            if point is None:
                finish_cluster()
                previous = None
                continue

            if previous is not None:
                gap = math.hypot(point[0] - previous[0], point[1] - previous[1])
                if gap > threshold:
                    finish_cluster()

            current.append(point)
            previous = point

        finish_cluster()
        return clusters

    def make_support_candidates(self, clusters: Sequence[np.ndarray]) -> List[SupportCluster]:
        """Keep short line-like clusters; reject long/curved edge fragments."""
        min_length = self._param_float('min_support_length')
        max_length = self._param_float('max_support_length')
        max_width = self._param_float('max_support_width')
        max_rms = self._param_float('max_cluster_line_rms')
        candidates: List[SupportCluster] = []

        for points in clusters:
            if len(points) < 2:
                continue

            center = np.mean(points, axis=0)
            centered = points - center
            covariance = centered.T @ centered / max(len(points), 1)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            axis = eigenvectors[:, int(np.argmax(eigenvalues))]
            normal = np.array([-axis[1], axis[0]])

            along = centered @ axis
            across = centered @ normal
            length = float(np.max(along) - np.min(along))
            width = float(np.max(across) - np.min(across))
            line_rms = float(np.sqrt(np.mean(across ** 2)))

            if not (min_length <= length <= max_length):
                continue
            if width > max_width or line_rms > max_rms:
                continue

            candidates.append(SupportCluster(
                points=points,
                center=center,
                axis=axis,
                length=length,
                width=width,
                linear_rms=line_rms,
            ))

        # Prevent an unusually cluttered scan from making the triple search huge.
        candidates.sort(key=lambda item: (item.linear_rms, -item.length, -len(item.points)))
        return candidates[:self._param_int('max_candidates')]

    @staticmethod
    def fit_center_line(centers: np.ndarray):
        """TLS/PCA line fit for the three support centers."""
        mean = np.mean(centers, axis=0)
        centered = centers - mean
        covariance = centered.T @ centered / len(centers)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        axis = eigenvectors[:, int(np.argmax(eigenvalues))]

        # A line has a 180-degree ambiguity. Choose the +X-facing equivalent,
        # so the reported yaw is stable and normally lies in [-90, +90] deg.
        if axis[0] < 0.0 or (abs(axis[0]) < 1e-9 and axis[1] < 0.0):
            axis = -axis

        normal = np.array([-axis[1], axis[0]])
        projections = centered @ axis
        residuals = centered @ normal
        rms = float(np.sqrt(np.mean(residuals ** 2)))
        max_error = float(np.max(np.abs(residuals)))

        t_min = float(np.min(projections))
        t_max = float(np.max(projections))
        start = mean + t_min * axis
        end = mean + t_max * axis
        center = (start + end) / 2.0
        dx = float(end[0] - start[0])
        dy = float(end[1] - start[1])
        span = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        return start, end, center, dx, dy, span, yaw, rms, max_error

    def choose_three_supports(self, candidates: Sequence[SupportCluster]):
        """Find the best three compact segments aligned over roughly 1 metre."""
        if len(candidates) < 3:
            return None

        expected_span = self._param_float('expected_span')
        min_span = self._param_float('min_span')
        max_span = self._param_float('max_span')
        min_spacing = self._param_float('min_support_spacing')
        max_rms = self._param_float('max_support_line_rms')
        max_error = self._param_float('max_support_line_error')

        best = None
        best_score = float('inf')

        for triple in combinations(candidates, 3):
            centers = np.asarray([item.center for item in triple], dtype=np.float64)
            result = self.fit_center_line(centers)
            start, end, center, dx, dy, span, yaw, rms, max_abs_error = result

            if not (min_span <= span <= max_span):
                continue
            if rms > max_rms or max_abs_error > max_error:
                continue

            axis = np.array([math.cos(yaw), math.sin(yaw)])
            projected = sorted(float(np.dot(p - center, axis)) for p in centers)
            gap_1 = projected[1] - projected[0]
            gap_2 = projected[2] - projected[1]
            if min(gap_1, gap_2) < min_spacing:
                continue

            # The three little support fragments should have a compatible
            # orientation with the line joining their centers. Use abs(dot)
            # because each fragment's PCA direction is itself sign-ambiguous.
            alignment_errors = []
            for item in triple:
                dot = float(np.clip(abs(np.dot(item.axis, axis)), 0.0, 1.0))
                alignment_errors.append(math.acos(dot))
            mean_alignment_error = float(np.mean(alignment_errors))

            span_error = abs(span - expected_span) / max(expected_span, 1e-6)
            line_error = rms / max(max_rms, 1e-6)
            spacing_error = abs(gap_1 - gap_2) / max(span, 1e-6)
            score = (1.8 * span_error + 1.2 * line_error
                     + 0.25 * spacing_error + 0.35 * mean_alignment_error / math.pi)

            if score < best_score:
                best_score = score
                best = {
                    'supports': triple,
                    'start': start,
                    'end': end,
                    'center': center,
                    'dx': dx,
                    'dy': dy,
                    'span': span,
                    'yaw': yaw,
                    'line_rms': rms,
                    'score': score,
                }

        return best

    def publish_pose(self, scan: LaserScan, detection) -> None:
        pose = PoseStamped()
        pose.header = scan.header
        pose.pose.position.x = float(detection['center'][0])
        pose.pose.position.y = float(detection['center'][1])
        pose.pose.position.z = 0.0
        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = math.sin(detection['yaw'] / 2.0)
        pose.pose.orientation.w = math.cos(detection['yaw'] / 2.0)
        self.pose_pub.publish(pose)

    @staticmethod
    def make_point(x: float, y: float, z: float = 0.0) -> Point:
        point = Point()
        point.x = float(x)
        point.y = float(y)
        point.z = float(z)
        return point

    def publish_markers(self, scan: LaserScan, detection) -> None:
        marker_array = MarkerArray()
        frame_id = scan.header.frame_id
        stamp = scan.header.stamp

        line = Marker()
        line.header.frame_id = frame_id
        line.header.stamp = stamp
        line.ns = 'pallet_pose'
        line.id = 0
        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD
        line.pose.orientation.w = 1.0
        line.scale.x = 0.035
        line.color.r = 0.1
        line.color.g = 1.0
        line.color.b = 0.2
        line.color.a = 1.0
        line.points = [
            self.make_point(*detection['start']),
            self.make_point(*detection['end']),
        ]
        marker_array.markers.append(line)

        supports = Marker()
        supports.header.frame_id = frame_id
        supports.header.stamp = stamp
        supports.ns = 'pallet_pose'
        supports.id = 1
        supports.type = Marker.SPHERE_LIST
        supports.action = Marker.ADD
        supports.pose.orientation.w = 1.0
        supports.scale.x = 0.075
        supports.scale.y = 0.075
        supports.scale.z = 0.075
        supports.color.r = 1.0
        supports.color.g = 0.85
        supports.color.b = 0.0
        supports.color.a = 1.0
        supports.points = [self.make_point(*item.center) for item in detection['supports']]
        marker_array.markers.append(supports)

        center = Marker()
        center.header.frame_id = frame_id
        center.header.stamp = stamp
        center.ns = 'pallet_pose'
        center.id = 2
        center.type = Marker.SPHERE
        center.action = Marker.ADD
        center.pose.position = self.make_point(*detection['center'])
        center.pose.orientation.w = 1.0
        center.scale.x = 0.11
        center.scale.y = 0.11
        center.scale.z = 0.11
        center.color.r = 0.0
        center.color.g = 0.8
        center.color.b = 1.0
        center.color.a = 1.0
        marker_array.markers.append(center)

        text_marker = Marker()
        text_marker.header.frame_id = frame_id
        text_marker.header.stamp = stamp
        text_marker.ns = 'pallet_pose'
        text_marker.id = 3
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.action = Marker.ADD
        text_marker.pose.position = self.make_point(
            detection['center'][0], detection['center'][1], 0.18
        )
        text_marker.pose.orientation.w = 1.0
        text_marker.scale.z = 0.14
        text_marker.color.r = 1.0
        text_marker.color.g = 1.0
        text_marker.color.b = 1.0
        text_marker.color.a = 1.0
        text_marker.text = (
            f"yaw={math.degrees(detection['yaw']):.1f} deg  "
            f"span={detection['span']:.2f} m"
        )
        marker_array.markers.append(text_marker)

        self.marker_pub.publish(marker_array)

    def clear_markers(self, scan: LaserScan) -> None:
        marker_array = MarkerArray()
        for marker_id in range(4):
            marker = Marker()
            marker.header.frame_id = scan.header.frame_id
            marker.header.stamp = scan.header.stamp
            marker.ns = 'pallet_pose'
            marker.id = marker_id
            marker.action = Marker.DELETE
            marker_array.markers.append(marker)
        self.marker_pub.publish(marker_array)

    def scan_callback(self, scan: LaserScan) -> None:
        scan_points = self.scan_to_points(scan)
        clusters = self.split_clusters(scan_points)
        candidates = self.make_support_candidates(clusters)
        detection = self.choose_three_supports(candidates)

        if detection is None:
            self.clear_markers(scan)
            now = self.get_clock().now()
            if (now - self.last_warning_time).nanoseconds > 2_000_000_000:
                self.get_logger().warning(
                    f'No pallet support-line found. clusters={len(clusters)}, '
                    f'line_candidates={len(candidates)}. Check ROI/cluster thresholds.'
                )
                self.last_warning_time = now
            return

        self.publish_pose(scan, detection)
        self.publish_markers(scan, detection)

        yaw_deg = math.degrees(detection['yaw'])
        self.get_logger().info(
            f"Pallet line: center=({detection['center'][0]:.3f}, "
            f"{detection['center'][1]:.3f}) m, "
            f"dx={detection['dx']:.3f} m, dy={detection['dy']:.3f} m, "
            f"yaw={yaw_deg:.2f} deg, span={detection['span']:.3f} m",
            throttle_duration_sec=1.0,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PalletPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
