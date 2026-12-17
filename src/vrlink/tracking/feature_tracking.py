"""Robust feature tracking using ORB + Lucas-Kanade optical flow.

Replaces Harris+NCC with ORB features and pyramidal Lucas-Kanade
for robust, real-time feature tracking.
"""
from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..shared.mathx import Vec3


@dataclass
class FeatureTrack:
    """A single feature track across frames."""
    track_id: int
    position: np.ndarray      # current (x, y) in pixels
    initial_position: np.ndarray  # initial position
    keypoint: cv2.KeyPoint    # ORB keypoint
    descriptor: np.ndarray    # ORB descriptor
    age: int = 0              # frames tracked
    inliers: int = 0          # consecutive inlier frames
    lost: bool = False


@dataclass
class TrackingResult:
    """Result of feature tracking between frames."""
    tracks: List[FeatureTrack]
    matched_keypoints_1: np.ndarray  # (N, 2) in frame 1
    matched_keypoints_2: np.ndarray  # (N, 2) in frame 2
    fundamental_matrix: Optional[np.ndarray] = None
    essential_matrix: Optional[np.ndarray] = None
    inlier_mask: Optional[np.ndarray] = None


class OrbFeatureTracker:
    """ORB feature detection and pyramidal Lucas-Kanade tracking.

    More robust than Harris+NCC for real-time VIO:
    - ORB features are rotation/scale invariant
    - LK optical flow tracks features frame-to-frame
    - RANSAC geometric verification
    - Automatic track management (init/extend/terminate)
    """

    def __init__(
        self,
        max_features: int = 500,
        min_features: int = 50,
        fast_threshold: int = 20,
        scale_factor: float = 1.2,
        n_levels: int = 8,
        edge_threshold: int = 31,
        patch_size: int = 31,
        lk_win_size: Tuple[int, int] = (21, 21),
        lk_max_level: int = 3,
        lk_criteria: Tuple[int, int, float] = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        ransac_threshold: float = 1.0,
        min_track_age: int = 3,
        max_track_age: int = 100,
    ):
        self.max_features = max_features
        self.min_features = min_features
        self.min_track_age = min_track_age
        self.max_track_age = max_track_age

        # ORB detector
        self.orb = cv2.ORB_create(
            nfeatures=max_features,
            scaleFactor=scale_factor,
            nlevels=n_levels,
            edgeThreshold=edge_threshold,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=patch_size,
            fastThreshold=fast_threshold
        )

        # LK optical flow parameters
        self.lk_win_size = lk_win_size
        self.lk_max_level = lk_max_level
        self.lk_criteria = lk_criteria

        # RANSAC threshold
        self.ransac_threshold = ransac_threshold

        # Track management
        self.tracks: List[FeatureTrack] = []
        self.next_track_id = 0
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_keypoints: Optional[List[cv2.KeyPoint]] = None
        self.prev_descriptors: Optional[np.ndarray] = None

    def process_frame(self, gray: np.ndarray, camera_matrix: np.ndarray) -> TrackingResult:
        """Process a new frame and track features.

        Args:
            gray: Grayscale image (H, W), uint8
            camera_matrix: Camera intrinsics K (3x3)

        Returns:
            TrackingResult with tracked features and geometric verification
        """
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            self._detect_features(gray)
            return TrackingResult(
                tracks=self.tracks,
                matched_keypoints_1=np.array([]),
                matched_keypoints_2=np.array([])
            )

        # Track existing features with LK optical flow
        if self.tracks:
            self._track_features(gray)

        # Detect new features if needed
        if len(self.tracks) < self.min_features:
            self._detect_features(gray)

        # Update track ages and remove old/lost tracks
        self._manage_tracks()

        # Prepare matched keypoints for geometric verification
        kpts_1, kpts_2 = self._get_matched_keypoints()

        # Geometric verification with fundamental/essential matrix
        F, E, mask = self._verify_geometry(kpts_1, kpts_2, camera_matrix)

        # Update track inlier status
        self._update_inliers(mask)

        self.prev_gray = gray.copy()

        return TrackingResult(
            tracks=self.tracks,
            matched_keypoints_1=kpts_1,
            matched_keypoints_2=kpts_2,
            fundamental_matrix=F,
            essential_matrix=E,
            inlier_mask=mask
        )

    def _detect_features(self, gray: np.ndarray):
        """Detect new ORB features in image."""
        # Create mask to avoid detecting near existing tracks
        mask = np.ones(gray.shape[:2], dtype=np.uint8) * 255
        for track in self.tracks:
            if not track.lost:
                x, y = int(track.position[0]), int(track.position[1])
                cv2.circle(mask, (x, y), 15, 0, -1)

        keypoints, descriptors = self.orb.detectAndCompute(gray, mask)

        if keypoints and len(keypoints) > 0:
            # Sort by response strength
            sorted_idx = np.argsort([-kp.response for kp in keypoints])
            keypoints = [keypoints[i] for i in sorted_idx]
            if descriptors is not None:
                descriptors = descriptors[sorted_idx]

            # Limit to max_features
            keypoints = keypoints[:self.max_features]
            descriptors = descriptors[:self.max_features] if descriptors is not None else None

            # Create new tracks
            for i, kp in enumerate(keypoints):
                track = FeatureTrack(
                    track_id=self.next_track_id,
                    position=np.array([kp.pt[0], kp.pt[1]], dtype=np.float32),
                    initial_position=np.array([kp.pt[0], kp.pt[1]], dtype=np.float32),
                    keypoint=kp,
                    descriptor=descriptors[i] if descriptors is not None else None
                )
                self.tracks.append(track)
                self.next_track_id += 1

        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors

    def _track_features(self, gray: np.ndarray):
        """Track existing features using LK optical flow."""
        if not self.tracks or self.prev_gray is None:
            return

        # Prepare previous points
        prev_pts = np.array([[t.position[0], t.position[1]] for t in self.tracks if not t.lost], dtype=np.float32)
        if len(prev_pts) == 0:
            return

        # Reshape for calcOpticalFlowPyrLK
        prev_pts = prev_pts.reshape(-1, 1, 2)

        # Lucas-Kanade optical flow
        next_pts, status, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, prev_pts, None,
            winSize=self.lk_win_size,
            maxLevel=self.lk_max_level,
            criteria=self.lk_criteria,
            flags=cv2.OPTFLOW_LK_GET_MIN_EIGENVALS
        )

        if next_pts is None:
            return

        next_pts = next_pts.reshape(-1, 2)
        status = status.flatten()

        # Update tracks
        new_tracks = []
        for i, track in enumerate(self.tracks):
            if track.lost:
                new_tracks.append(track)
                continue

            if status[i] == 1 and err[i] is not None and err[i] < 50:
                # Successful track
                track.position = next_pts[i]
                track.age += 1
                track.keypoint = cv2.KeyPoint(
                    track.position[0], track.position[1],
                    track.keypoint.size,
                    track.keypoint.angle,
                    track.keypoint.response,
                    track.keypoint.octave,
                    track.keypoint.class_id
                )
                new_tracks.append(track)
            else:
                # Track lost
                track.lost = True
                new_tracks.append(track)

        self.tracks = new_tracks

    def _manage_tracks(self):
        """Remove old/lost tracks, keep healthy ones."""
        self.tracks = [
            t for t in self.tracks
            if not t.lost and t.age <= self.max_track_age
        ]

    def _get_matched_keypoints(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get matched keypoints between previous and current frame."""
        kpts_1 = []
        kpts_2 = []

        for track in self.tracks:
            if track.lost:
                continue
            # Initial position (in prev frame) vs current position
            kpts_1.append(track.initial_position)
            kpts_2.append(track.position)

        return np.array(kpts_1, dtype=np.float32), np.array(kpts_2, dtype=np.float32)

    def _verify_geometry(
        self,
        kpts_1: np.ndarray,
        kpts_2: np.ndarray,
        K: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Verify matches with fundamental/essential matrix RANSAC."""
        if len(kpts_1) < 8 or len(kpts_2) < 8:
            return None, None, None

        # Essential matrix with RANSAC
        E, mask = cv2.findEssentialMat(
            kpts_2, kpts_1, K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=self.ransac_threshold
        )

        if E is None:
            return None, None, None

        # Recover pose
        _, R, t, mask = cv2.recoverPose(E, kpts_2, kpts_1, K, mask=mask)

        return None, E, mask.flatten() if mask is not None else None

    def _update_inliers(self, mask: Optional[np.ndarray]):
        """Update track inlier status based on RANSAC mask."""
        if mask is None:
            return

        idx = 0
        for track in self.tracks:
            if track.lost:
                continue
            if idx < len(mask) and mask[idx]:
                track.inliers += 1
            else:
                track.inliers = 0
            idx += 1

    def reset(self):
        """Reset tracker state."""
        self.tracks.clear()
        self.next_track_id = 0
        self.prev_gray = None
        self.prev_keypoints = None
        self.prev_descriptors = None


class OrbVioBackend:
    """Visual-inertial odometry using ORB features and LK tracking."""

    def __init__(
        self,
        K: np.ndarray,
        config=None
    ):
        self.K = np.asarray(K, dtype=float).reshape(3, 3)
        self.config = config

        self.tracker = OrbFeatureTracker(
            max_features=500,
            min_features=50,
            fast_threshold=20,
            ransac_threshold=1.5
        )

        self.position = np.zeros(3)
        self.orientation = np.eye(3)
        self.last_result: Optional[TrackingResult] = None
        self.lost_frames = 0
        self.unscaled_frames = 0
        self.scale_history = []

    def process_frame(
        self,
        image: np.ndarray,
        dt: float,
        imu_delta_v: Optional[np.ndarray] = None
    ) -> Optional[TrackingResult]:
        """Process a new frame."""
        gray = self._to_gray(image)

        result = self.tracker.process_frame(gray, self.K)
        self.last_result = result

        if result.matched_keypoints_1.shape[0] < 8:
            self.lost_frames += 1
            return None

        # Metric scale from IMU
        scale = 0.0
        if imu_delta_v is not None and dt > 1e-6:
            scale = float(np.linalg.norm(imu_delta_v)) * dt
        if scale <= 1e-6:
            scale = 0.5 * dt
            self.unscaled_frames += 1

        # Median filter scale
        self.scale_history.append(scale)
        if len(self.scale_history) > 10:
            self.scale_history.pop(0)
        filtered_scale = float(np.median(self.scale_history))

        # Recover pose from essential matrix
        if result.essential_matrix is not None and result.inlier_mask is not None:
            kpts_1 = result.matched_keypoints_1
            kpts_2 = result.matched_keypoints_2
            mask = result.inlier_mask

            _, R, t, _ = cv2.recoverPose(
                result.essential_matrix,
                kpts_2[mask.astype(bool)],
                kpts_1[mask.astype(bool)],
                self.K
            )

            # Apply scale
            t = t.flatten() * np.median(self.scale_history) if self.scale_history else t.flatten() * scale

            # Update pose
            self.orientation = self.orientation @ R.T
            self.position += self.orientation @ (-R.T @ t)

        self.tracker.prev_keypoints = self.tracker.prev_keypoints
        return result

    def _to_gray(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image

    def reset(self):
        self.tracker.reset()
        self.position[:] = 0.0
        self.orientation = np.eye(3)
        self.lost_frames = 0
        self.unscaled_frames = 0
        self.scale_history.clear()