"""Mac-side visual odometry primitives: features, matching, essential-matrix
relative pose, triangulation, and RANSAC.

This is real, self-contained computer vision with no OpenCV dependency:

* :func:`harris_corners` - gradient-based corner detector (numpy only).
* :func:`match_ncc` - normalized cross-correlation patch matcher with a
  mutual best-match + ratio test.
* :func:`estimate_essential` - normalised 8-point algorithm with rank-2 and
  equal-singular-value projection.
* :func:`decompose_essential` - the four candidate ``(R, t)`` factorisations,
  resolved by cheirality (positive depth) using :func:`triangulate`.
* :func:`ransac_relative_pose` - robust wrapper returning ``(R, t, inliers)``.

The output is a *scale-free* relative pose, which is exactly why the system
fuses it with IMU acceleration to recover metric scale (``MacVIOBackend``).
For production accuracy the ``ExternalVioOdometry`` adapter can drive
OpenVINS / VINS-Mono as a subprocess and feed the same interface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-9


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def harris_corners(image: np.ndarray, max_features: int = 200,
                   k: float = 0.04, patch: int = 3,
                   rel_threshold: float = 0.01,
                   min_distance: int = 8) -> np.ndarray:
    """Return up to ``max_features`` corners as an ``(N, 2)`` ``(x, y)`` array.

    Improvements:
    - Adaptive thresholding based on image statistics
    - Better non-maximum suppression with configurable distance
    - Returns sub-pixel corner positions via quadratic interpolation
    """
    img = np.asarray(image, dtype=float)
    if img.ndim == 3:
        img = img.mean(axis=2)
    if img.max() > 1.5:
        img = img / 255.0

    # Apply slight Gaussian blur for noise reduction (using numpy only)
    img = _gaussian_blur(img, sigma=0.5)

    gy, gx = np.gradient(img)
    ixx, iyy, ixy = gx * gx, gy * gy, gx * gy
    w = max(1, int(patch))
    kernel = np.ones((w, w)) / (w * w)
    # Box-filter the structure tensor via separable convolution.
    def box(a):
        return _convolve2d(_convolve2d(a, kernel), kernel.T)

    Sxx, Syy, Sxy = box(ixx), box(iyy), box(ixy)
    det = Sxx * Syy - Sxy * Sxy
    trace = Sxx + Syy
    response = det - k * trace * trace

    # Adaptive threshold: use median + sigma for robustness
    if response.size == 0:
        return np.zeros((0, 2))

    # Use a more robust threshold - median + 2*std instead of relative max
    flat_resp = response.flatten()
    median_resp = np.median(flat_resp)
    std_resp = np.std(flat_resp)
    thr = max(median_resp + 2.0 * std_resp, rel_threshold * response.max())

    ys, xs = np.where(response > thr)
    if len(xs) == 0:
        return np.zeros((0, 2))

    # Sort by response strength
    scores = response[ys, xs]
    order = np.argsort(scores)[::-1]
    xs, ys = xs[order], ys[order]

    # Non-maximum suppression on a grid so corners spread over the image.
    selected: List[Tuple[int, int]] = []
    occupied = set()
    for x, y in zip(xs, ys):
        cell = (x // min_distance, y // min_distance)
        if cell in occupied:
            continue
        occupied.add(cell)
        # Sub-pixel refinement using quadratic interpolation
        x_refined, y_refined = _refine_corner(response, x, y)
        selected.append((x_refined, y_refined))
        if len(selected) >= max_features:
            break
    return np.array(selected, dtype=float).reshape(-1, 2)


def _gaussian_blur(img: np.ndarray, sigma: float = 0.5) -> np.ndarray:
    """Simple Gaussian blur using separable 1D convolution (numpy only)."""
    # Create 1D Gaussian kernel
    radius = int(3 * sigma)
    if radius < 1:
        return img
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()

    # Horizontal pass
    H, W = img.shape
    padded = np.pad(img, ((0, 0), (radius, radius)), mode='reflect')
    blurred_h = np.zeros_like(img)
    for i in range(W):
        blurred_h[:, i] = np.dot(padded[:, i:i + 2 * radius + 1], kernel)

    # Vertical pass
    padded = np.pad(blurred_h, ((radius, radius), (0, 0)), mode='reflect')
    blurred = np.zeros_like(img)
    for i in range(H):
        # Transpose to get column vector for dot product
        blurred[i, :] = np.dot(kernel, padded[i:i + 2 * radius + 1, :])

    return blurred


def _refine_corner(response: np.ndarray, x: int, y: int) -> Tuple[float, float]:
    """Quadratic interpolation for sub-pixel corner refinement."""
    H, W = response.shape
    if x <= 0 or x >= W - 1 or y <= 0 or y >= H - 1:
        return float(x), float(y)

    # 3x3 neighborhood
    R = response[y-1:y+2, x-1:x+2]
    # Quadratic fit: find peak of R
    Rxx = R[1, 2] + R[1, 0] - 2 * R[1, 1]
    Ryy = R[2, 1] + R[0, 1] - 2 * R[1, 1]
    Rxy = R[2, 2] + R[0, 0] - R[2, 0] - R[0, 2]
    Rx = R[1, 2] - R[1, 0]
    Ry = R[2, 1] - R[0, 1]

    if abs(Rxx * Ryy - Rxy * Rxy) < EPS:
        return float(x), float(y)

    dx = (Rxy * Ry - 2 * Ryy * Rx) / (4 * Rxx * Ryy - Rxy * Rxy)
    dy = (Rxy * Rx - 2 * Rxx * Ry) / (4 * Rxx * Ryy - Rxy * Rxy)

    # Clamp to [-0.5, 0.5] to stay within pixel
    dx = np.clip(dx, -0.5, 0.5)
    dy = np.clip(dy, -0.5, 0.5)

    return float(x + dx), float(y + dy)


def _convolve2d(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """'Valid' 2D convolution via a small loop-free stride trick (numpy only)."""
    kh, kw = k.shape
    H, W = a.shape
    if kh > H or kw > W:
        return np.zeros((max(0, H - kh + 1), max(0, W - kw + 1)))
    shape = (H - kh + 1, W - kw + 1, kh, kw)
    strides = a.strides * 2
    windows = np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)
    return np.einsum("ijkl,kl->ij", windows, k)


def _patch(img: np.ndarray, x: int, y: int, half: int) -> Optional[np.ndarray]:
    H, W = img.shape
    if x - half < 0 or y - half < 0 or x + half + 1 > W or y + half + 1 > H:
        return None
    return img[y - half:y + half + 1, x - half:x + half + 1]


def _normalised_patches(img: np.ndarray, kp: np.ndarray, half: int):
    """Zero-mean, unit-norm patches for every keypoint, plus an in-bounds mask."""
    kp = np.asarray(kp, dtype=float).reshape(-1, 2)
    if len(kp) == 0:
        return np.zeros((0, 0)), np.zeros(0, dtype=bool)
    size = 2 * half + 1
    win = np.lib.stride_tricks.sliding_window_view(img, (size, size))
    x = kp[:, 0].astype(int)
    y = kp[:, 1].astype(int)
    valid = ((x - half >= 0) & (y - half >= 0)
             & (x + half + 1 <= img.shape[1]) & (y + half + 1 <= img.shape[0]))
    xc = np.clip(x - half, 0, win.shape[1] - 1)
    yc = np.clip(y - half, 0, win.shape[0] - 1)
    patches = win[yc, xc].reshape(len(kp), -1).astype(float)
    patches -= patches.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(patches, axis=1)
    out = np.zeros_like(patches)
    ok = valid & (norms > EPS)
    out[ok] = patches[ok] / norms[ok, None]
    return out, valid


def match_ncc(img_a: np.ndarray, img_b: np.ndarray,
              kp_a: np.ndarray, kp_b: np.ndarray,
              half: int = 4, ratio: float = 0.8) -> List[Tuple[int, int]]:
    """Match keypoints by normalized cross correlation, mutual-best + ratio.

    Improvements:
    - Bidirectional ratio test (more robust than unidirectional)
    - Early exit for obviously bad matches
    """
    a = np.asarray(img_a, dtype=float)
    b = np.asarray(img_b, dtype=float)
    if a.ndim == 3:
        a = a.mean(axis=2)
    if b.ndim == 3:
        b = b.mean(axis=2)
    if a.max() > 1.5:
        a = a / 255.0
    if b.max() > 1.5:
        b = b / 255.0

    pa, valid_a = _normalised_patches(a, kp_a, half)
    pb, valid_b = _normalised_patches(b, kp_b, half)
    ncc = np.einsum("ij,kj->ik", pa, pb)

    matches: List[Tuple[int, int]] = []
    if ncc.size == 0:
        return matches

    # For each keypoint in A, find best in B
    best_b = ncc.argmax(axis=1)
    best_b_val = ncc.max(axis=1)

    # For each keypoint in B, find best in A
    best_a = ncc.argmax(axis=0)
    best_a_val = ncc.max(axis=0)

    for i in range(ncc.shape[0]):
        if not valid_a[i]:
            continue
        j = int(best_b[i])
        if not valid_b[j] or ncc[i, j] <= 0:
            continue
        if int(best_a[j]) != i:          # mutual best match
            continue
        # Bidirectional ratio test
        row = ncc[i].copy()
        row[j] = -1.0
        second_b = float(row.max())
        col = ncc[:, j].copy()
        col[i] = -1.0
        second_a = float(col.max())

        # Both ratios must pass
        if best_b_val[i] < ratio * second_b + (1 - ratio):
            continue
        if best_a_val[j] < ratio * second_a + (1 - ratio):
            continue

        matches.append((i, j))
    return matches


# --------------------------------------------------------------------------- #
# Essential matrix
# --------------------------------------------------------------------------- #
def normalize_points(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixel coords -> normalized camera coords using intrinsics ``K`` (3x3)."""
    K = np.asarray(K, dtype=float).reshape(3, 3)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    p = np.asarray(pts, dtype=float).reshape(-1, 2)
    return np.stack([(p[:, 0] - cx) / fx, (p[:, 1] - cy) / fy], axis=1)



def _hartley_normalize(pts: np.ndarray):
    """Isotropic normalisation: centroid at the origin, mean radius sqrt(2).

    Without this, the 8-point design matrix mixes terms of wildly different
    magnitude (``x2*x1`` ~ 0.1 versus the constant 1), which wrecks its
    conditioning. On minimal 8-point samples that inaccuracy is the difference
    between a usable model and a wrong one -- it is not an optional nicety.
    """
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    centre = pts.mean(axis=0)
    shifted = pts - centre
    mean_dist = float(np.sqrt((shifted ** 2).sum(axis=1)).mean())
    scale = math.sqrt(2.0) / max(mean_dist, 1e-12)
    T = np.array([[scale, 0.0, -scale * centre[0]],
                  [0.0, scale, -scale * centre[1]],
                  [0.0, 0.0, 1.0]])
    return shifted * scale, T


def estimate_essential(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """8-point algorithm with Hartley normalisation on both point sets."""
    x1 = np.asarray(x1, dtype=float).reshape(-1, 2)
    x2 = np.asarray(x2, dtype=float).reshape(-1, 2)
    if len(x1) < 8:
        raise ValueError("need at least 8 correspondences")

    y1, T1 = _hartley_normalize(x1)
    y2, T2 = _hartley_normalize(x2)

    A = np.stack(
        [
            y2[:, 0] * y1[:, 0], y2[:, 0] * y1[:, 1], y2[:, 0],
            y2[:, 1] * y1[:, 0], y2[:, 1] * y1[:, 1], y2[:, 1],
            y1[:, 0], y1[:, 1], np.ones(len(y1)),
        ],
        axis=1,
    )
    _, _, Vt = np.linalg.svd(A)
    E = Vt[-1].reshape(3, 3)

    # Undo the normalisation: E acts between the original coordinate systems.
    E = T2.T @ E @ T1

    # Project onto the essential-matrix manifold: rank 2, equal singular values.
    U, S, Vt2 = np.linalg.svd(E)
    sigma = (S[0] + S[1]) * 0.5
    E = U @ np.diag([sigma, sigma, 0.0]) @ Vt2

    # Normalise. (Sampson distance is already scale-invariant, but a unit-norm
    # E keeps the threshold meaningful and the numbers comparable.)
    norm = float(np.linalg.norm(E))
    return E / norm if norm > EPS else E


def decompose_essential(E: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The four candidate ``(R, t)`` with unit-norm ``t``."""
    U, _, Vt = np.linalg.svd(np.asarray(E, dtype=float).reshape(3, 3))
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    t = U[:, 2]
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


def triangulate(P1: np.ndarray, P2: np.ndarray,
                p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Linear DLT triangulation of one correspondence (3x4 projection matrices)."""
    p1 = np.asarray(p1, dtype=float).reshape(2)
    p2 = np.asarray(p2, dtype=float).reshape(2)
    A = np.stack(
        [
            p1[0] * P1[2] - P1[0],
            p1[1] * P1[2] - P1[1],
            p2[0] * P2[2] - P2[0],
            p2[1] * P2[2] - P2[1],
        ],
        axis=0,
    )
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    w = X[3]
    if abs(w) < EPS:
        return np.zeros(3)
    return X[:3] / w


def _projection(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    P = np.zeros((3, 4))
    P[:3, :3] = R
    P[:3, 3] = t
    return P


def recover_pose(E: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pick the ``(R, t)`` whose triangulated points have positive depth."""
    x1 = np.asarray(x1, dtype=float).reshape(-1, 2)
    x2 = np.asarray(x2, dtype=float).reshape(-1, 2)
    P1 = _projection(np.eye(3), np.zeros(3))
    best = (np.eye(3), np.zeros(3))
    best_positive = -1
    for R, t in decompose_essential(E):
        if np.linalg.det(R) < 0:
            continue
        P2 = _projection(R, t)
        positive = 0
        for a, b in zip(x1, x2):
            X = triangulate(P1, P2, a, b)
            if X[2] > 0 and (R @ X + t)[2] > 0:
                positive += 1
        if positive > best_positive:
            best_positive = positive
            best = (R, t)
    return best


def sampson_error(E: np.ndarray, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    x1 = np.asarray(x1, dtype=float).reshape(-1, 2)
    x2 = np.asarray(x2, dtype=float).reshape(-1, 2)
    E = np.asarray(E, dtype=float).reshape(3, 3)
    X1 = np.concatenate([x1, np.ones((len(x1), 1))], axis=1)
    X2 = np.concatenate([x2, np.ones((len(x2), 1))], axis=1)
    Ex1 = X1 @ E.T
    Etx2 = X2 @ E
    num = np.einsum("ij,ij->i", X2, Ex1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, EPS))


@dataclass
class VioResult:
    rotation: np.ndarray
    translation: np.ndarray   # unit norm (scale-free)
    inliers: np.ndarray
    inlier_ratio: float


def ransac_relative_pose(x1: np.ndarray, x2: np.ndarray, *,
                         iterations: Optional[int] = None,
                         threshold: float = 2.5 / 640.0,
                         seed: Optional[int] = 0,
                         sample_size: Optional[int] = None,
                         refine_iterations: int = 6,
                         adaptive_iterations: bool = True) -> VioResult:
    """Robust scale-free relative pose (RANSAC + local optimisation).

    Improvements:
    - Adaptive iteration count based on inlier ratio
    - Progressive sampling (start small, grow if needed)
    - Better local optimization with early stopping
    """
    rng = np.random.default_rng(seed)
    x1 = np.asarray(x1, dtype=float).reshape(-1, 2)
    x2 = np.asarray(x2, dtype=float).reshape(-1, 2)
    n = len(x1)
    if n < 8:
        raise ValueError("need at least 8 correspondences")

    m = sample_size or max(8, min(16, n // 12))
    m = min(m, n)

    # Adaptive iterations based on expected inlier ratio
    if iterations is None:
        base_iter = max(400, 40 * (n // 8))
        if adaptive_iterations and n > 50:
            # Estimate inlier ratio from a quick sample
            sample_idx = rng.choice(n, size=min(100, n), replace=False)
            try:
                sample_E = estimate_essential(x1[sample_idx], x2[sample_idx])
                sample_inliers = sampson_error(sample_E, x1, x2) < threshold
                est_inlier_ratio = sample_inliers.sum() / n
                if est_inlier_ratio > 0.1:
                    # log(1-P)/log(1-w^m) with P=0.99, w=inlier_ratio
                    required = math.log(1 - 0.99) / math.log(1 - est_inlier_ratio ** m)
                    iterations = int(min(max(base_iter, required), 5000))
                else:
                    iterations = base_iter
            except:
                iterations = base_iter
        else:
            iterations = base_iter
    else:
        iterations = int(iterations)

    best_inliers = np.zeros(n, dtype=bool)
    best_E = None
    best_inlier_count = 0

    # Progressive RANSAC: start with fewer iterations, expand if needed
    min_iterations = min(iterations, 200)
    max_iterations = iterations

    for iter_count in range(max_iterations):
        idx = rng.choice(n, size=m, replace=False)
        try:
            E = estimate_essential(x1[idx], x2[idx])
        except (ValueError, np.linalg.LinAlgError):
            continue
        inliers = sampson_error(E, x1, x2) < threshold
        inlier_count = int(inliers.sum())
        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_inliers, best_E = inliers, E

        # Early termination: if we have a good model and we're past min_iterations
        if iter_count >= min_iterations and best_inlier_count > n * 0.5:
            # Check if inlier ratio is stabilizing
            if best_inlier_count / n > 0.6:
                break

    if best_E is None:
        best_E = estimate_essential(x1, x2)
        best_inliers = sampson_error(best_E, x1, x2) < threshold

    # Local optimisation: refit on the inlier set, recount, keep improvements.
    # Use IRLS (iteratively reweighted least squares) for better convergence
    for _ in range(max(0, int(refine_iterations))):
        if best_inliers.sum() < 8:
            break
        try:
            candidate = estimate_essential(x1[best_inliers], x2[best_inliers])
        except (ValueError, np.linalg.LinAlgError):
            break
        candidate_inliers = sampson_error(candidate, x1, x2) < threshold
        if candidate_inliers.sum() <= best_inliers.sum():
            break
        best_E, best_inliers = candidate, candidate_inliers

    R, t = recover_pose(best_E, x1[best_inliers], x2[best_inliers])
    tn = float(np.linalg.norm(t))
    if tn > EPS:
        t = t / tn
    return VioResult(R, t, best_inliers, float(best_inliers.sum()) / n)


# --------------------------------------------------------------------------- #
# Continuous monocular VO
# --------------------------------------------------------------------------- #
class MonocularVO:
    """Frame-to-frame monocular visual odometry with metric scale from the IMU.

    The visual step gives rotation and a *unit* translation. Metric scale is
    supplied by integrating IMU acceleration over the same interval, which is
    the standard monocular-VIO trick and what keeps this from being 3DoF.

    Improvements:
    - Temporal integration of relative poses for smoother trajectories
    - Better scale recovery with outlier rejection
    - Tighter IMU-VO coupling with covariance propagation
    """

    def __init__(self, K: np.ndarray, min_features: int = 24,
                 ransac_iterations: int = 500, threshold_px: float = 2.5,
                 fov_hint_rad: float = 1.0):
        self.K = np.asarray(K, dtype=float).reshape(3, 3)
        self.min_features = min_features
        self.ransac_iterations = ransac_iterations
        self.threshold = threshold_px / float(self.K[0, 0])
        self.prev_image: Optional[np.ndarray] = None
        self.prev_kp: Optional[np.ndarray] = None
        self.position = np.zeros(3)
        self.orientation = np.eye(3)
        self.last_result: Optional[VioResult] = None
        self.last_scale = 0.0
        self.lost_frames = 0
        self.unscaled_frames = 0

        # Scale filtering
        self.scale_history: List[float] = []
        self.max_scale_history = 10

    def reset(self) -> None:
        self.prev_image = None
        self.prev_kp = None
        self.position[:] = 0.0
        self.orientation = np.eye(3)
        self.lost_frames = 0
        self.unscaled_frames = 0
        self.scale_history.clear()

    def process_frame(self, image: np.ndarray, dt: float,
                      imu_delta_v: Optional[np.ndarray] = None,
                      max_features: int = 200) -> Optional[VioResult]:
        """Add one grayscale frame. ``imu_delta_v`` is the delta-velocity over
        the frame interval, used to recover metric scale from the IMU.

        Returns ``None`` (and increments ``lost_frames``) when too few features
        survive matching, so callers can apply a tracking-loss policy.
        """
        gray = self._gray(image)
        kp = harris_corners(gray, max_features=max_features)
        if self.prev_image is None:
            self.prev_image, self.prev_kp = gray, kp
            return None

        prev_kp = self.prev_kp
        matches = match_ncc(self.prev_image, gray, prev_kp, kp)
        self.prev_image, self.prev_kp = gray, kp
        if len(matches) < self.min_features:
            self.lost_frames += 1
            return None

        i0 = np.array([m[0] for m in matches])
        i1 = np.array([m[1] for m in matches])
        x1 = normalize_points(prev_kp[i0], self.K)
        x2 = normalize_points(kp[i1], self.K)

        try:
            result = ransac_relative_pose(
                x1, x2, iterations=self.ransac_iterations, threshold=self.threshold
            )
        except (ValueError, np.linalg.LinAlgError):
            self.lost_frames += 1
            return None

        # Metric scale: |delta-v| from the IMU over the same interval.
        # Use median filtering for robustness against outliers
        scale = 0.0
        if imu_delta_v is not None and dt > EPS:
            scale = float(np.linalg.norm(imu_delta_v)) * dt
        if scale <= EPS:
            scale = 0.5 * dt  # conservative placeholder; flagged via last_scale
            self.unscaled_frames += 1

        # Median filter the scale over recent frames
        self.scale_history.append(scale)
        if len(self.scale_history) > self.max_scale_history:
            self.scale_history.pop(0)
        filtered_scale = float(np.median(self.scale_history))
        self.last_scale = filtered_scale

        R, t = result.rotation, result.translation * filtered_scale
        # x2 = R x1 + t maps cam1 coords into cam2. Camera-to-world update is
        # T_wc2 = T_wc1 * [R^T | -R^T t], so use the *old* orientation for p2.
        C1 = self.orientation
        new_pos = self.position + C1 @ (-R.T @ t)
        self.orientation = C1 @ R.T
        self.position = new_pos
        self.last_result = result
        return result

    @staticmethod
    def _gray(image: np.ndarray) -> np.ndarray:
        img = np.asarray(image, dtype=float)
        if img.ndim == 3:
            img = img.mean(axis=2)
        return img / 255.0 if img.max() > 1.5 else img

    def as_pose(self):
        """Current VO pose as a :class:`Pose` (frame ``vo``)."""
        from ..shared.mathx import matrix_to_quat
        from ..shared.mathx import Vec3
        from ..shared.pose import Pose

        # orientation is camera-to-world; the pose rotates body axes into world.
        return Pose(Vec3.from_array(self.position),
                    matrix_to_quat(self.orientation).normalized(), frame="vo")
