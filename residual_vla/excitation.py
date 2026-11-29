"""Isolate motion observability with the same camera and solver as the task runs."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .calibration import OnlineExtrinsics, pose_error, project
from .tabletop import K, NOMINAL, encoders, fk, moved_camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/excitation.csv"))
    args = parser.parse_args()
    rows = []
    for seed in range(3000, 3064):
        truth = moved_camera(seed, 12, 1.1)
        for amplitude in (.01, .20):
            rng = np.random.default_rng(seed)
            est = OnlineExtrinsics(NOMINAL, K, "motion")
            for frame in range(16):
                phase = .64 * frame
                tip = [.35 + amplitude*.6*np.sin(phase),
                       amplitude*np.cos(phase), .23 + amplitude*.8*np.sin(1.7*phase)]
                xyz = fk(encoders(tip))
                pixels = project(xyz, truth, K) + rng.normal(0, .6, (len(xyz), 2))
                pixels[rng.random(len(xyz)) < .3] = np.nan
                est.observe(xyz, pixels)
            angle, mm = pose_error(est.pose, truth)
            rows.append(dict(seed=seed, path_amplitude_m=amplitude, updates=est.updates,
                             camera_deg=angle, camera_mm=mm))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
