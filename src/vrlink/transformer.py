"""Coordinate system transformation between phone and Blender.

Orbitals uses different coordinate conventions:
- Phone (Android sensor): X=right, Y=down, Z=forward (portrait)
  But camera is typically used in landscape, so effective:
  - Phone camera: X=right, Y=down, Z=forward (landscape)
- Blender: X=right, Y=up, Z=backward (right-handed, Z-up)

This module provides transformations between these coordinate systems.
"""
from __future__ import annotations

import math
import numpy as np
from typing import Tuple

from .shared.mathx import Quaternion, Vec3, quat_from_ypr, quat_to_ypr
from .shared.pose import Pose


# Phone camera coordinate system (landscape, camera facing away from user)
# X: right, Y: down, Z: forward (out of screen)
# This is a right-handed system with Y-down

# Blender coordinate system (standard)
# X: right, Y: up, Z: backward
# This is a right-handed system with Y-up

# Transformation matrix from phone camera to Blender coordinates
# Phone: X_right, Y_down, Z_forward
# Blender: X_right, Y_up, Z_back
# Mapping: X_phone -> X_blender, Y_phone -> -Y_blender, Z_phone -> -Z_blender
_PHONE_TO_BLENDER = np.array([
    [1,  0,  0, 0],
    [0,  0, -1, 0],
    [0, -1,  0, 0],
    [0,  0,  0,  1]
], dtype=np.float64)

_BLENDER_TO_PHONE = np.linalg.inv(_PHONE_TO_BLENDER)


def phone_position_to_blender(phone_pos: np.ndarray) -> np.ndarray:
    """Convert phone position (X_right, Y_down, Z_forward) to Blender (X_right, Y_up, Z_back)."""
    pos = np.asarray(phone_pos, dtype=float).reshape(3)
    # X stays same, Y_down -> -Y_up, Z_forward -> -Z_back
    return np.array([pos[0], -pos[1], -pos[2]], dtype=np.float64)


def blender_position_to_phone(blender_pos: np.ndarray) -> np.ndarray:
    """Convert Blender position to phone coordinates."""
    pos = np.asarray(blender_pos, dtype=float).reshape(3)
    return np.array([pos[0], -pos[1], -pos[2]], dtype=np.float64)


def phone_quaternion_to_blender(phone_quat: np.ndarray) -> np.ndarray:
    """Convert phone quaternion (w, x, y, z) to Blender quaternion.

    Phone: X=right, Y=down, Z=forward
    Blender: X=right, Y=up, Z=back

    Rotation: 180° around X axis (Y_down->Y_up, Z_forward->Z_back)
    """
    q = np.asarray(phone_quat, dtype=float).reshape(4)
    w, x, y, z = q[0], q[1], q[2], q[3]

    # 180° rotation around X axis: q_x180 = (cos(90°), sin(90°), 0, 0) = (0, 1, 0, 0)
    # q_blender = q_x180 * q_phone * q_x180^-1 = q_x180 * q_phone * q_x180 (since q_x180^-1 = q_x180)
    # q_x180 = (0, 1, 0, 0)
    # Result: (w, x, y, z) -> (w, x, -z, -y)
    return np.array([w, x, -z, -y], dtype=np.float64)


def blender_quaternion_to_phone(blender_quat: np.ndarray) -> np.ndarray:
    """Convert Blender quaternion to phone quaternion."""
    # Inverse of phone_to_blender
    q = np.asarray(blender_quat, dtype=float).reshape(4)
    w, x, y, z = q[0], q[1], q[2], q[3]
    # Inverse: (w, x, y, z) -> (w, x, -z, -y) (same transform, self-inverse)
    return np.array([w, x, -z, -y], dtype=np.float64)


def phone_pose_to_blender(phone_pose: Pose) -> Pose:
    """Convert phone Pose to Blender coordinate system."""
    blender_pos = phone_position_to_blender(phone_pose.position.v)
    blender_quat = phone_quaternion_to_blender(phone_pose.orientation.to_array())
    return Pose(
        Vec3.from_array(blender_pos),
        Quaternion.from_array(blender_quat),
        phone_pose.frame,
        phone_pose.timestamp_ns,
        phone_pose.confidence
    )


def blender_pose_to_phone(blender_pose: Pose) -> Pose:
    """Convert Blender Pose to phone coordinate system."""
    phone_pos = blender_position_to_phone(blender_pose.position.v)
    phone_quat = blender_quaternion_to_phone(blender_pose.orientation.to_array())
    return Pose(
        Vec3.from_array(phone_pos),
        Quaternion.from_array(phone_quat),
        blender_pose.frame,
        blender_pose.timestamp_ns,
        blender_pose.confidence
    )


# Camera intrinsics conversion
def phone_camera_intrinsics_to_blender(K_phone: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    """Convert phone camera intrinsics to Blender camera parameters.

    Phone: K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    Blender: uses lens angle (FOV) and shift

    Returns dict with Blender camera settings.
    """
    K = np.asarray(K_phone, dtype=float).reshape(3, 3)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Blender uses horizontal FOV in radians
    fov_x = 2 * math.atan(image_width / (2 * fx))
    fov_y = 2 * math.atan(image_height / (2 * fy))

    # Principal point offset (shift)
    shift_x = (cx - image_width / 2) / image_width
    shift_y = (cy - image_height / 2) / image_height

    return {
        'fov_x': fov_x,
        'fov_y': fov_y,
        'shift_x': shift_x,
        'shift_y': shift_y,
        'lens_unit': 'FOV',
    }


# For Blender addon: convert Mac pose to Blender camera transform
def mac_pose_to_blender_camera(mac_pose: Pose) -> Tuple[np.ndarray, np.ndarray]:
    """Convert Mac VIO pose to Blender camera location and rotation.

    Returns (location, rotation_euler) where rotation is in XYZ Euler order.
    """
    # Convert Mac pose (Y-up, -Z forward) to Blender (Z-up, -Y forward)
    # Mac: X right, Y up, -Z forward
    # Blender: X right, Y up, Z back
    pos = mac_pose.position.v
    location = np.array([pos[0], pos[1], -pos[2]], dtype=np.float64)

    # Convert quaternion
    quat = mac_pose.orientation
    rot = phone_quaternion_to_blender(quat.to_array())  # Same conversion

    # Convert to Euler angles (XYZ order for Blender)
    from .shared.mathx import quat_to_ypr
    yaw, pitch, roll = quat_to_ypr(Quaternion.from_array(rot))

    # Blender uses XYZ Euler, but we need to account for coordinate system
    # Blender camera points down -Z, so we need to adjust
    euler = np.array([pitch, roll, yaw], dtype=np.float64)  # XYZ order

    return location, euler


def blender_camera_to_mac_pose(location: np.ndarray, euler: np.ndarray) -> Pose:
    """Convert Blender camera location and Euler rotation to Mac VIO pose."""
    # Inverse of mac_pose_to_blender_camera
    pos = np.array([location[0], location[1], -location[2]], dtype=np.float64)

    # Convert Euler to quaternion
    pitch, roll, yaw = euler[0], euler[1], euler[2]
    from .shared.mathx import quat_from_ypr
    q = quat_from_ypr(yaw, pitch, roll)

    # Convert to phone quaternion convention
    blender_quat = np.array([q.w, q.x, q.y, q.z], dtype=np.float64)
    phone_quat = blender_quaternion_to_phone(blender_quat)

    from .shared.mathx import Quaternion, Vec3
    return Pose(
        Vec3.from_array(np.array([pos[0], pos[1], -pos[2]])),
        Quaternion.from_array(phone_quat)
    )


# Calibration and focal length estimation
def estimate_focal_length_from_fov(fov_deg: float, image_width: int) -> float:
    """Estimate focal length in pixels from horizontal FOV and image width."""
    return 0.5 * image_width / math.tan(math.radians(fov_deg) * 0.5)


def estimate_fov_from_focal_length(focal_length_px: float, image_width: int) -> float:
    """Estimate horizontal FOV in degrees from focal length and image width."""
    return 2 * math.degrees(math.atan(image_width / (2 * focal_length_px)))


def calibrate_camera_from_chessboard(
    corners_list: list,
    board_size: Tuple[int, int],
    square_size: float,
    image_size: Tuple[int, int]
) -> dict:
    """Calibrate camera from chessboard images.

    Returns dict with K, dist_coeffs, rvecs, tvecs.
    """
    # Prepare object points
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2) * square_size

    objpoints = []
    imgpoints = []

    for corners in corners_list:
        if corners is not None:
            objpoints.append(objp)
            imgpoints.append(corners)

    if len(objpoints) < 3:
        raise ValueError("Need at least 3 chessboard views for calibration")

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    return {
        'K': K,
        'dist': dist,
        'rvecs': rvecs,
        'tvecs': tvecs,
        'rms_error': ret
    }


def project_points_3d_to_2d(points_3d: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Project 3D points to 2D image coordinates."""
    # points_3d: (N, 3) in world coordinates
    # R, t: camera pose (world to camera)
    # Returns (N, 2) image coordinates
    R = np.asarray(R).reshape(3, 3)
    t = np.asarray(t).reshape(3)
    K = np.asarray(K).reshape(3, 3)

    # Transform to camera coordinates
    pts_cam = (points_3d @ R.T) + t

    # Project
    pts_2d = pts_cam[:, :2] / pts_cam[:, 2:3]

    # Apply intrinsics
    pts_2d = pts_2d @ K[:2, :2].T + K[:2, 2]

    return pts_2d


def unproject_points_2d_to_3d(
    points_2d: np.ndarray,
    depths: np.ndarray,
    K_inv: np.ndarray
) -> np.ndarray:
    """Unproject 2D points with known depths to 3D camera coordinates.

    Args:
        points_2d: (N, 2) pixel coordinates
        depths: (N,) depth values (Z in camera coordinates)
        K_inv: inverse camera matrix (3x3)

    Returns:
        (N, 3) points in camera coordinates
    """
    pts_h = np.concatenate([points_2d, np.ones((len(points_2d), 1))], axis=1)
    pts_cam = (pts_h @ K_inv.T) * depths[:, np.newaxis]
    return pts_cam


# Export
__all__ = [
    'phone_position_to_blender',
    'blender_position_to_phone',
    'phone_quaternion_to_blender',
    'blender_quaternion_to_phone',
    'phone_pose_to_blender',
    'blender_pose_to_phone',
    'phone_camera_intrinsics_to_blender',
    'mac_pose_to_blender_camera',
    'blender_camera_to_mac_pose',
    'estimate_focal_length_from_fov',
    'estimate_fov_from_focal_length',
    'calibrate_camera_from_chessboard',
    'project_points_3d_to_2d',
    'unproject_points_2d_to_3d',
]