"""All transforms map base-frame metres to OpenCV camera-frame metres."""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def pose_matrix(vector):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(vector[:3]).as_matrix()
    T[:3, 3] = vector[3:]
    return T


def project(points, T, K):
    camera = np.asarray(points) @ T[:3, :3].T + T[:3, 3]
    homogeneous = camera @ K.T
    out = np.full(homogeneous.shape[:-1] + (2,), np.nan)
    return np.divide(homogeneous[..., :2], homogeneous[..., 2:], out=out,
                     where=homogeneous[..., 2:] > 1e-5)


def pose_error(estimate, truth):
    rot = Rotation.from_matrix(estimate[:3, :3] @ truth[:3, :3].T)
    centers = [-T[:3, :3].T @ T[:3, 3] for T in (estimate, truth)]
    return np.degrees(rot.magnitude()), 1000 * np.linalg.norm(centers[0] - centers[1])


@dataclass
class Frame:
    xyz: np.ndarray
    uv: np.ndarray
    valid: np.ndarray


class OnlineExtrinsics:
    """Causal rolling robust fit. Landmark row identities persist across frames."""

    def __init__(self, nominal, K, mode="combined", window=6):
        if mode not in {"combined", "anchor", "motion"} or window < 2:
            raise ValueError("invalid residual mode or window")
        self.pose = np.array(nominal, dtype=float, copy=True)
        self.K = np.asarray(K, dtype=float)
        if (self.K.shape != (3, 3) or not np.isfinite(self.K).all()
                or min(self.K[0, 0], self.K[1, 1]) <= 0
                or self.K[0, 1] != 0 or self.K[1, 0] != 0
                or not np.allclose(self.K[2], [0, 0, 1])):
            raise ValueError("expected a zero-skew pinhole K in observation pixels")
        if (self.pose.shape != (4, 4) or not np.isfinite(self.pose).all()
                or not np.allclose(self.pose[3], [0, 0, 0, 1])
                or not np.allclose(self.pose[:3, :3].T @ self.pose[:3, :3], np.eye(3))
                or not np.isclose(np.linalg.det(self.pose[:3, :3]), 1)):
            raise ValueError("nominal must be a rigid base-to-camera transform")
        self.mode = mode
        self.frames = deque(maxlen=window)
        self.status = "prior"
        self.updates = 0

    def observe(self, xyz, uv, visible=None):
        xyz, uv = np.array(xyz, dtype=float), np.array(uv, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or uv.shape != (len(xyz), 2):
            raise ValueError("expected matched [N,3] FK and [N,2] pixels")
        if self.frames and xyz.shape != self.frames[-1].xyz.shape:
            raise ValueError("landmark row identities must be stable")
        valid = np.isfinite(xyz).all(1) & np.isfinite(uv).all(1)
        if visible is not None:
            if np.shape(visible) != valid.shape:
                raise ValueError("visibility must have shape [N]")
            valid &= np.asarray(visible, dtype=bool)
        # A coherent jump after a good fit starts a fresh stationary window.
        if self.mode != "motion" and self.updates and valid.sum() >= 4:
            error = np.linalg.norm(project(xyz[valid], self.pose, self.K) - uv[valid], axis=1)
            if np.mean(error > 8) >= 0.8:
                self.frames.clear()
        self.frames.append(Frame(xyz, uv, valid))
        self.status = "held"
        if valid.sum() < 2:
            return self.pose.copy()
        frames = list(self.frames)
        X = np.concatenate([f.xyz for f in frames])
        U = np.concatenate([f.uv for f in frames])
        V = np.concatenate([f.valid for f in frames])
        ids = np.flatnonzero(V) if self.mode != "motion" else np.empty(0, int)
        pairs = []
        if self.mode != "anchor":
            for t in range(1, len(frames)):
                shared = np.flatnonzero(frames[t-1].valid & frames[t].valid)
                pairs.extend(t * len(xyz) + shared)
        current = np.array(pairs, dtype=int)
        previous = current - len(xyz)
        if len(ids) + len(current) < 6:
            return self.pose.copy()
        # Local left correction avoids the axis-angle discontinuity at 180 deg.
        prior = self.pose
        points = X @ prior[:3, :3].T + prior[:3, 3]
        points[~V] = [0, 0, 1]
        def evaluate(x, derivative):
            pixels, J = cv2.projectPoints(points, x[:3], x[3:], self.K, None)
            values = J[:, :6].reshape(-1, 2, 6) if derivative else pixels.reshape(-1, 2) - U
            rows = np.concatenate([values[ids], (values[current] - values[previous]) / np.sqrt(2)])
            return rows.reshape(-1, 6) if derivative else rows.ravel()

        fit = least_squares(evaluate, np.zeros(6), args=(False,),
                            jac=lambda x, _: evaluate(x, True), loss="huber",
                            f_scale=1.5, max_nfev=30)
        singular = np.linalg.svd(fit.jac, compute_uv=False)
        candidate = pose_matrix(fit.x) @ prior
        # With ~1 px noise, reject directions with >~0.033 rad or m
        # linearized standard error. Rotation (rad) and translation (m) use unit scales.
        depth = X[V] @ candidate[2, :3] + candidate[2, 3]
        if (fit.success and singular[-1] > 30 and singular[-1] > 1e-5 * singular[0]
                and np.all(depth > 0.02) and np.median(np.abs(fit.fun)) < 3):
            self.pose = candidate
            self.updates += 1
            self.status = "updated"
        return self.pose.copy()
