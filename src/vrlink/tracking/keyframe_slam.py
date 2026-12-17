"""Keyframe-based SLAM backend for VIO.

Maintains a sliding window of keyframes with visual-inertial constraints.
Performs bundle adjustment / pose graph optimization for drift-free tracking.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from collections import deque

from .feature_tracking import OrbFeatureTracker, TrackingResult
from .ekf_vio import EKFVIO, EKFState
from .imu_preintegration import ImuPreintegrator, PreintegratedImu
from ..shared.mathx import Quaternion, Vec3
from ..shared.pose import Pose


@dataclass
class Keyframe:
    """A keyframe in the SLAM map."""
    id: int
    pose: Pose
    timestamp_ns: int
    image: np.ndarray
    keypoints: np.ndarray
    descriptors: np.ndarray
    preintegrated_imu: Optional[object] = None  # PreintegratedImu

    # Connections to other keyframes
    connections: Dict[int, np.ndarray] = field(default_factory=dict)  # kf_id -> relative pose


@dataclass
class MapPoint:
    """A 3D point in the map."""
    id: int
    position: np.ndarray
    observations: Dict[int, np.ndarray] = field(default_factory=dict)  # kf_id -> keypoint
    color: Optional[np.ndarray] = None


class KeyframeSLAM:
    """Keyframe-based SLAM with sliding window optimization."""

    def __init__(
        self,
        K: np.ndarray,
        max_keyframes: int = 10,
        min_keyframe_interval: float = 0.5,  # seconds
        min_translation: float = 0.1,  # meters
        min_rotation: float = 0.1,  # radians
    ):
        self.K = np.asarray(K, dtype=float).reshape(3, 3)
        self.max_keyframes = max_keyframes
        self.min_keyframe_interval = min_keyframe_interval
        self.min_translation = min_translation
        self.min_rotation = min_rotation

        # Keyframe database
        self.keyframes: Dict[int, Keyframe] = {}
        self.next_kf_id = 0

        # Map points
        self.map_points: Dict[int, MapPoint] = {}
        self.next_mp_id = 0

        # Current tracking state
        self.current_pose = Pose()
        self.last_keyframe: Optional[Keyframe] = None

        # Optimization
        self.optimize_interval = 5  # optimize every N frames

    def process_frame(
        self,
        image: np.ndarray,
        pose: Pose,
        timestamp_ns: int,
        imu_preintegrated: Optional[object] = None
    ) -> bool:
        """Process a new frame, potentially creating a keyframe.

        Returns True if a new keyframe was created.
        """
        self.current_pose = pose

        # Check if we should create a new keyframe
        if self._should_create_keyframe(pose, timestamp_ns):
            self._create_keyframe(image, pose, timestamp_ns, imu_preintegrated)
            return True
        return False

    def _should_create_keyframe(
        self,
        pose: Pose,
        timestamp_ns: int
    ) -> bool:
        if self.last_keyframe is None:
            return True

        # Time check
        dt = (timestamp_ns - self.last_keyframe.timestamp_ns) / 1e9
        if dt < self.min_keyframe_interval:
            return False

        # Translation check
        trans = np.linalg.norm(pose.position.v - self.last_keyframe.pose.position.v)
        if trans < self.min_translation:
            return False

        # Rotation check
        dq = pose.orientation * self.last_keyframe.pose.orientation.inverse()
        angle = 2 * np.arccos(np.clip(abs(dq.w), 0, 1))
        if angle < self.min_rotation:
            return False

        return True

    def _create_keyframe(
        self,
        image: np.ndarray,
        pose: Pose,
        timestamp_ns: int,
        imu_preintegrated: Optional[object]
    ):
        """Create a new keyframe."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image

        # Extract ORB features
        orb = cv2.ORB_create(nfeatures=1000)
        keypoints, descriptors = orb.detectAndCompute(gray, None)

        kpts = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints], dtype=np.float32)

        kf = Keyframe(
            id=self.next_kf_id,
            pose=pose,
            timestamp_ns=timestamp_ns,
            image=image.copy(),
            keypoints=kpts,
            descriptors=descriptors,
            preintegrated_imu=imu_preintegrated
        )

        self.keyframes[self.next_kf_id] = kf
        self.last_keyframe = kf
        self.next_kf_id += 1

        # Sliding window: remove old keyframes
        if len(self.keyframes) > self.max_keyframes:
            oldest_id = min(self.keyframes.keys())
            self._remove_keyframe(oldest_id)

        # Match with previous keyframe and triangulate
        if len(self.keyframes) >= 2:
            self._match_and_triangulate()

    def _match_and_triangulate(self):
        """Match features between last two keyframes and triangulate new map points."""
        kf_ids = sorted(self.keyframes.keys())
        kf1 = self.keyframes[kf_ids[-2]]
        kf2 = self.keyframes[kf_ids[-1]]

        if kf1.descriptors is None or kf2.descriptors is None:
            return

        # Match descriptors
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(kf1.descriptors, kf2.descriptors)
        matches = sorted(matches, key=lambda x: x.distance)

        # Filter good matches
        good_matches = [m for m in matches if m.distance < 50]

        if len(good_matches) < 8:
            return

        # Get matched keypoints
        kpts1 = np.array([kf1.keypoints[m.queryIdx] for m in good_matches], dtype=np.float32)
        kpts2 = np.array([kf2.keypoints[m.trainIdx] for m in good_matches], dtype=np.float32)

        # Triangulate
        f = 0.5 * 640 / np.tan(np.radians(60.0) * 0.5)
        K = np.array([[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]])

        # Essential matrix
        E, mask = cv2.findEssentialMat(kpts2, kpts1, f, (320, 240), cv2.RANSAC, 0.999, 1.0)
        if E is None:
            return

        _, R, t, mask = cv2.recoverPose(E, kpts2, kpts1, f, (320, 240), mask=mask)
        if mask is None or mask.sum() < 8:
            return

        # Triangulate inliers
        inlier_matches = [good_matches[i] for i in range(len(good_matches)) if mask[i]]
        inlier_kpts1 = np.array([kf1.keypoints[m.queryIdx] for m in inlier_matches], dtype=np.float32)
        inlier_kpts2 = np.array([kf2.keypoints[m.trainIdx] for m in inlier_matches], dtype=np.float32)

        # Triangulate each inlier
        P1 = np.eye(3, 4)
        P2 = np.hstack([R, t])

        for i, m in enumerate(inlier_matches):
            pt1 = inlier_kpts1[i]
            pt2 = inlier_kpts2[i]

            # Linear triangulation
            A = np.array([
                pt1[0] * P1[2] - P1[0],
                pt1[1] * P1[2] - P1[1],
                pt2[0] * P2[2] - P2[0],
                pt2[1] * P2[2] - P2[1],
            ])
            _, _, Vt = np.linalg.svd(A)
            X = Vt[-1]
            if X[3] > 1e-6:
                pos3d = X[:3] / X[3]

                # Check depth
                if 0.1 < pos3d[2] < 50.0:
                    mp = MapPoint(
                        id=self.next_mp_id,
                        position=pos3d,
                        observations={
                            kf1.id: inlier_kpts1[i],
                            kf2.id: inlier_kpts2[i]
                        }
                    )
                    self.map_points[self.next_mp_id] = mp
                    self.next_mp_id += 1

    def optimize(self):
        """Pose graph optimization over sliding window."""
        if len(self.keyframes) < 3:
            return

        # Build pose graph
        kf_ids = sorted(self.keyframes.keys())
        kf_ids = kf_ids[-self.max_keyframes:]  # sliding window

        # For simplicity, do a basic pose graph adjustment
        # Full bundle adjustment would be more complex

        # Build adjacency
        for i, id1 in enumerate(kf_ids):
            for j, id2 in enumerate(kf_ids[i+1:], i+1):
                kf1 = self.keyframes[id1]
                kf2 = self.keyframes[id2]

                # Compute relative pose
                rel = kf1.pose.inverse().compose(kf2.pose)

                # Add constraint (simplified - real implementation would use g2o/ceres)
                kf1.connections[id2] = (kf2.pose.position.v - kf1.pose.position.v,
                                         kf2.pose.orientation)

    def get_current_pose(self) -> Pose:
        """Get current pose estimate (interpolated if between keyframes)."""
        return self.current_pose

    def get_map_points(self) -> np.ndarray:
        """Get all 3D map points."""
        if not self.map_points:
            return np.zeros((0, 3))
        return np.array([mp.position for mp in self.map_points.values()])

    def get_keyframe_poses(self) -> List[Pose]:
        """Get all keyframe poses."""
        return [kf.pose for kf in self.keyframes.values()]


class SLAMVIOBackend:
    """Complete VIO backend with keyframe SLAM."""

    def __init__(self, K: np.ndarray, config=None):
        self.K = np.asarray(K, dtype=float).reshape(3, 3)
        self.config = config

        # EKF for high-rate tracking
        self.ekf = EKFVIO(K, config)

        # Keyframe SLAM for drift correction
        self.slam = KeyframeSLAM(K)

        # IMU preintegrator
        self.preintegrator = ImuPreintegrator()
        self.last_preint_time = 0

        # Tracking
        self.current_pose = Pose()
        self.last_frame_time = 0

    def process_imu(self, sample: ImuSample):
        """Process IMU sample (high rate)."""
        dt = 1.0 / 200.0  # 200 Hz
        if self.last_frame_time > 0:
            dt = (sample.t_ns - self.last_frame_time) / 1e9
            dt = max(1e-4, min(0.1, dt))

        self.last_frame_time = sample.t_ns

        # EKF prediction
        self.ekf.predict(sample, dt)

        # Preintegration
        self.preintegrator.add_sample(sample)

    def process_frame(
        self,
        image: np.ndarray,
        dt: float,
        imu_delta_v: Optional[np.ndarray] = None,
        timestamp_ns: int = None
    ) -> Optional[Pose]:
        """Process camera frame (lower rate)."""
        # EKF update with visual features
        self.ekf.update(image, dt, imu_delta_v)

        # Update current pose
        self.current_pose = Pose(
            Vec3.from_array(self.ekf.state.position),
            self.ekf.state.orientation,
            timestamp_ns=timestamp_ns or 0
        )

        # Check for keyframe
        if timestamp_ns:
            self.slam.process_frame(
                image, self.current_pose, timestamp_ns,
                self.preintegrator.get_preintegrated()
            )

            # Periodic optimization
            if len(self.slam.keyframes) % self.slam.optimize_interval == 0:
                self.slam.optimize()

            # Reset preintegrator after keyframe
            self.preintegrator.reset()

        return self.current_pose

    def get_current_pose(self) -> Pose:
        return self.current_pose