"""RGB-only visual observations and encoder FK for a small reaching experiment."""
import cv2
import numpy as np
import torch

from .calibration import project
from .transition import PhysicalTransition


SIZE = (320, 240)
K = np.array([[290., 0, 159.5], [0, 290., 119.5], [0, 0, 1.]])
TARGET_HEIGHT = 0.10
INSTRUCTIONS = ("touch the red disk", "touch the blue disk")
# Exact RGB codes for the controlled renderer's labeled robot features and disks.
COLORS = [(244, 196, 30), (40, 198, 92), (220, 120, 220), (40, 220, 220),
          (235, 150, 60), (160, 195, 45), (175, 110, 240), (70, 175, 250),
          (240, 45, 45), (35, 65, 245)]


def look_at(eye, target):
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0., 0., 1.])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z])
    T[:3, 3] = -T[:3, :3] @ eye
    return T


EYE = np.array([0.84, -0.61, 0.79])
FOCUS = np.array([0.30, 0.0, 0.17])
NOMINAL = look_at(EYE, FOCUS)


def moved_camera(seed, degrees, radius):
    rng = np.random.default_rng(seed)
    offset = EYE - FOCUS
    azimuth = np.arctan2(offset[1], offset[0])
    elevation = np.arcsin(offset[2] / np.linalg.norm(offset))
    da, de, distance_sign = rng.choice([-1, 1], 3)
    step = np.radians(degrees) / np.sqrt(2)
    azimuth += da * step
    elevation += de * step
    unit = np.array([np.cos(elevation) * np.cos(azimuth),
                     np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    return look_at(FOCUS + unit * np.linalg.norm(offset) * radius**int(distance_sign), FOCUS)


def encoders(position):
    x, y, z = position
    radius, height = np.hypot(x, y), z - 0.24
    c = (radius**2 + height**2 - 0.32**2 - 0.30**2) / (2 * 0.32 * 0.30)
    elbow = -np.arccos(np.clip(c, -1., 1.))
    shoulder = np.arctan2(height, radius) - np.arctan2(0.30*np.sin(elbow), 0.32+0.30*np.cos(elbow))
    return np.array([np.arctan2(y, x), shoulder, elbow])


def fk(q):
    yaw, shoulder, elbow = q
    radial = np.array([np.cos(yaw), np.sin(yaw), 0.])
    side = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    up = np.array([0., 0., 1.])
    base = np.array([0., 0., 0.24])
    joint = base + 0.32 * (np.cos(shoulder)*radial + np.sin(shoulder)*up)
    tip = joint + 0.30 * (np.cos(shoulder+elbow)*radial + np.sin(shoulder+elbow)*up)
    return np.stack([base - .06*up, base + .04*side, .5*(base+joint) - .03*side,
                     joint, joint + .035*side, .5*(joint+tip), tip - .035*side, tip])


def render(landmarks, disks, T, missing, jitter):
    xyz = np.vstack([landmarks, disks])
    uv = project(xyz, T, K) + jitter
    depth = xyz @ T[2, :3] + T[2, 3]
    image = np.full((SIZE[1], SIZE[0], 3), 26, np.uint8)
    for i in np.argsort(-depth):
        if missing[i] or not np.isfinite(uv[i]).all():
            continue
        center = tuple(np.rint(uv[i]).astype(int))
        cv2.circle(image, center, 3 if i < len(landmarks) else 5, COLORS[i], -1)
    return image


def detect(image):
    points = np.full((len(COLORS), 2), np.nan)
    for i, color in enumerate(COLORS):
        m = cv2.moments(cv2.inRange(image, color, color), binaryImage=True)
        if m["m00"] >= 8:
            points[i] = [m["m10"]/m["m00"], m["m01"]/m["m00"]]
    return points


def sample_positions(rng, n):
    return rng.uniform([.28, -.20, TARGET_HEIGHT], [.49, .20, TARGET_HEIGHT], (n, 3))


def language_features(disks_uv, instruction):
    index = INSTRUCTIONS.index(instruction)
    rays = (disks_uv - K[:2, 2]) / K.diagonal()[:2]
    # Two-slot controlled vocabulary, with visual slots gated by instruction.
    gated = np.zeros((2, 2))
    gated[index] = rays[index]
    return gated.ravel()


def tensor(values):
    return torch.as_tensor(np.asarray(values), dtype=torch.float32)


class TablePolicy:
    """Fit a linear transition readout and Cartesian action head on nominal demos."""

    def __init__(self, seed=731):
        self.transition = PhysicalTransition(4)
        rng = np.random.default_rng(seed)
        rows, goals, actions, deltas = [], [], [], []
        for _ in range(512):
            disks = sample_positions(rng, 2)
            tip = sample_positions(rng, 1)[0] + [0, 0, rng.uniform(0, .12)]
            index = rng.integers(2)
            goal = disks[index]
            uv = project(disks, NOMINAL, K) + rng.normal(0, .5, (2, 2))
            rows.append([*language_features(uv, INSTRUCTIONS[index]), 1.])
            future_uv = (project(goal, NOMINAL, K) - K[:2, 2]) / K.diagonal()[:2]
            goals.append([*future_uv, goal[2]])
            deltas.append(goal - tip)
            actions.append(.45 * (goal - tip))
        weights = np.linalg.lstsq(rows, goals, rcond=None)[0]
        with torch.no_grad():
            self.transition.readout.weight.copy_(tensor(weights[:-1].T))
            self.transition.readout.bias.copy_(tensor(weights[-1]))
        self.action_weights = np.linalg.lstsq(deltas, actions, rcond=None)[0]

    @torch.inference_mode()
    def act(self, disks_uv, instruction, tip, pose):
        feature = language_features(disks_uv, instruction)
        if not np.isfinite(feature).all():
            return np.zeros(3)
        _, motion = self.transition(tensor(feature)[None, None], tensor(tip)[None],
                                    tensor(pose)[None], tensor(NOMINAL)[None])
        return np.clip(motion[0, :3].numpy() @ self.action_weights, -.045, .045)
