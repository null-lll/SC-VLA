"""Paired closed-loop tabletop experiments. Run with python -m residual_vla.evaluate."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .calibration import OnlineExtrinsics, pose_error, project
from .tabletop import (INSTRUCTIONS, K, NOMINAL, TablePolicy, detect, encoders, fk,
                       moved_camera, render, sample_positions)


CONDITIONS = {"nominal": (0, 1), "small": (5, 1.05), "large": (35, 1.4),
              "mid_bump": (12, 1.10), "blackout": (12, 1.10)}
MODES = ("fixed", "anchor", "motion", "combined", "oracle")


def rollout(policy, seed, condition, mode):
    rng = np.random.default_rng(seed)
    disks = sample_positions(rng, 2)
    position = sample_positions(rng, 1)[0] + [0, 0, .12]
    index = seed % 2
    moved = moved_camera(seed, *CONDITIONS[condition])
    active = mode in {"anchor", "motion", "combined"}
    estimator = OnlineExtrinsics(NOMINAL, K, mode if active else "combined")
    last_uv = np.full((2, 2), np.nan)
    angles, distances, flow_errors, latency = [], [], [], []
    first_lock = None
    horizon = 16
    for t in range(horizon):
        truth = NOMINAL if condition == "mid_bump" and t < 5 else moved
        landmarks = fk(encoders(position))
        missing = rng.random(10) < .30
        if condition == "blackout" and 2 <= t <= 8:
            missing[:8] = True
        image = render(landmarks, disks, truth, missing, rng.normal(0, .6, (10, 2)))
        observations = detect(image)
        start = perf_counter()
        if active:
            pose = estimator.observe(landmarks, observations[:8])
        else:
            pose = truth if mode == "oracle" else NOMINAL
        latency.append((perf_counter() - start) * 1000)
        seen = np.isfinite(observations[8:]).all(1)
        last_uv[seen] = observations[8:][seen]
        action = policy.act(last_uv, INSTRUCTIONS[index], landmarks[-1], pose)
        next_tip = fk(encoders(landmarks[-1] + action))[-1]
        # Scoring only. Neither policy nor solver receives the moved transform.
        angle, dist = pose_error(pose, truth)
        angles.append(angle)
        distances.append(dist)
        if (condition != "mid_bump" or t >= 5) and first_lock is None and angle < 2 and dist < 20:
            first_lock = t - (5 if condition == "mid_bump" else 0) + 1
        endpoints = np.stack([landmarks[-1], next_tip])
        predicted = np.diff(project(endpoints, pose, K), axis=0)
        measured = np.diff(project(endpoints, truth, K), axis=0)
        flow_errors.append(float(np.linalg.norm(predicted - measured)))
        position = next_tip
    error = 1000 * np.linalg.norm(position - disks[index])
    return dict(seed=seed, condition=condition, mode=mode, success=int(error < 15),
                terminal_mm=error, camera_deg=angles[-1], camera_mm=distances[-1],
                mean_flow_px=np.mean(flow_errors), first_lock_frame=first_lock,
                updates=estimator.updates, solve_p50_ms=np.median(latency))


def summarize(rows):
    results = {}
    rng = np.random.default_rng(9432)
    for condition in CONDITIONS:
        results[condition] = {}
        fixed = [r["success"] for r in rows if r["condition"] == condition and r["mode"] == "fixed"]
        for mode in MODES:
            group = [r for r in rows if r["condition"] == condition and r["mode"] == mode]
            outcomes = np.array([r["success"] for r in group])
            change = outcomes - fixed
            indices = rng.integers(0, len(group), (4000, len(group)))
            ci = np.quantile(change[indices].mean(1), [.025, .975])
            locks = [r["first_lock_frame"] for r in group if r["first_lock_frame"] is not None]
            results[condition][mode] = {
                "episodes": len(group), "successes": int(outcomes.sum()),
                "success_rate": outcomes.mean(), "paired_gain_over_fixed": change.mean(),
                "paired_bootstrap_95": ci.tolist(), "ever_locked": len(locks),
                "first_lock_median_if_locked": float(np.median(locks)) if locks else None,
                **{f"median_{k}": float(np.median([r[k] for r in group])) for k in
                   ("terminal_mm", "camera_deg", "camera_mm", "mean_flow_px", "solve_p50_ms")}}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("results/tabletop"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    policy = TablePolicy()
    rows = []
    for condition in CONDITIONS:
        for seed in range(args.start_seed, args.start_seed + args.seeds):
            for mode in MODES:
                rows.append(rollout(policy, seed, condition, mode))
        print(f"finished {condition}", flush=True)
    with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summarize(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
