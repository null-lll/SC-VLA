"""LIBERO client: build nominal references, export demonstrations, or evaluate a server."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import OnlineExtrinsics, pose_error
from .landmarks import LinkFeatureBank


CAM = "agentview"
RES = 256


def reset_env(env):
    from robosuite.utils.errors import RandomizationError
    # The pinned LIBERO wrapper's finally/continue swallows renderer failures.
    for _ in range(20):
        try:
            return env.env.reset()
        except RandomizationError:
            continue
    raise RuntimeError("LIBERO placement sampler failed on 20 attempts")


def body_transform(sim, index):
    T = np.eye(4)
    T[:3, :3] = sim.data.body_xmat[index].reshape(3, 3)
    T[:3, 3] = sim.data.body_xpos[index]
    return T


def camera(sim):
    from robosuite.utils.camera_utils import get_camera_intrinsic_matrix, get_camera_extrinsic_matrix
    K = get_camera_intrinsic_matrix(sim, CAM, RES, RES)
    world_from_base = body_transform(sim, sim.model.body_name2id("robot0_link0"))
    camera_from_world = np.linalg.inv(get_camera_extrinsic_matrix(sim, CAM))
    return K, camera_from_world @ world_from_base, world_from_base


def install_camera_pose(sim, pose, world_from_base):
    camera_id = sim.model.camera_name2id(CAM)
    world_from_gl = world_from_base @ np.linalg.inv(pose) @ np.diag([1., -1., -1., 1.])
    parent = body_transform(sim, sim.model.cam_bodyid[camera_id])
    local = np.linalg.solve(parent, world_from_gl)
    sim.model.cam_pos[camera_id] = local[:3, 3]
    xyzw = Rotation.from_matrix(local[:3, :3]).as_quat()
    sim.model.cam_quat[camera_id] = xyzw[[3, 0, 1, 2]]
    sim.forward()
    if not np.allclose(camera(sim)[1], pose, atol=1e-5):
        raise ValueError("scene camera did not accept the requested fixture pose")


def reference_view(sim):
    from robosuite.utils.camera_utils import get_camera_segmentation, get_real_depth_map
    rgb, depth = sim.render(width=RES, height=RES, camera_name=CAM, depth=True)
    segmentation = get_camera_segmentation(sim, CAM, RES, RES)
    geom = segmentation[..., 1]
    mask = (segmentation[..., 0] == 5) & (geom >= 0) & (geom < sim.model.ngeom)
    body_ids = np.full(geom.shape, -1, dtype=int)
    body_ids[mask] = sim.model.geom_bodyid[geom[mask]]
    bodies = {}
    for body in np.unique(body_ids[mask]):
        name = sim.model.body_id2name(int(body))
        if name and name.startswith(("robot0_link", "gripper0_")):
            bodies[body] = name, body_transform(sim, body)
    _, pose, base = camera(sim)
    return rgb[::-1], get_real_depth_map(sim, depth[::-1]), body_ids, bodies, pose @ np.linalg.inv(base)


def observed_geometry(sim, bank, world_from_base, tip_world):
    inv_base = np.linalg.inv(world_from_base)
    transforms = {name: inv_base @ body_transform(sim, sim.model.body_name2id(str(name)))
                  for name in np.unique(bank.links)}
    rgb = sim.render(width=RES, height=RES, camera_name=CAM)[::-1]
    xyz, uv = bank.observe(rgb, transforms)
    tip = inv_base[:3, :3] @ tip_world + inv_base[:3, 3]
    return np.vstack([xyz, tip]), np.vstack([uv, [np.nan, np.nan]])


def policy_observation(obs, instruction, keys):
    from evaluation.libero.run_eval import _quat2axisangle
    from utils import image_tools
    images = [image_tools.convert_to_uint8(image_tools.resize_with_pad(
        np.ascontiguousarray(obs[key][::-1, ::-1]), 448, 448))
        for key in ("agentview_image", "robot0_eye_in_hand_image")]
    return {keys[0]: images[0], keys[1]: images[1], "task": instruction,
            "observation.state": np.concatenate([obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]])}


def prepare_demos(args, env, instruction):
    import h5py
    if not args.demos:
        raise ValueError("provide the task's LIBERO HDF5 demonstration file")
    reset_env(env)
    K, nominal, base = camera(env.sim)
    with h5py.File(args.demos, "r") as file:
        data = file["data"]
        names = sorted(data, key=lambda n: int(n.split("_")[-1]))
        selected = names[args.start:args.start + args.count]
        if len(selected) != args.count:
            raise ValueError("requested demonstrations are unavailable")
        if args.command == "bank":
            def views():
                for name in selected:
                    for state in data[name]["states"][::8]:
                        env.set_init_state(state)
                        yield reference_view(env.sim)
            args.bank.parent.mkdir(parents=True, exist_ok=True)
            LinkFeatureBank.from_views(views(), K).save(args.bank)
            return
        bank = LinkFeatureBank.load(args.bank)
        shifted = shift_pose(nominal, args)
        install_camera_pose(env.sim, shifted, base)
        for name in selected:
            series = {}
            states = data[name]["states"]
            for state in states:
                obs = env.set_init_state(state)
                xyz, uv = observed_geometry(env.sim, bank, base, obs["robot0_eef_pos"])
                sample = policy_observation(obs, instruction, args.camera_keys)
                sample["state"] = sample.pop("observation.state")
                sample.pop("task")
                for key, value in dict(sample, xyz=xyz, uv=uv).items():
                    series.setdefault(key, []).append(value)
            path = args.out / f"{args.suite}_{args.task}_{name}.npz"
            temp = path.with_suffix(".npz.tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **series, K=K, nominal=nominal,
                    action=data[name]["actions"][:], tip_index=-1, task=np.asarray(instruction))
            temp.replace(path)


def shift_pose(nominal, args):
    correction = np.eye(4)
    correction[:3, :3] = Rotation.from_euler("y", args.yaw_deg, degrees=True).as_matrix()
    correction[0, 3] = args.camera_x_m
    return correction @ nominal


def geometry_probe(args, env):
    """Exercise RGB/FK in an actual task scene, using open-loop diagnostic motions."""
    def action(t):
        phase = t * .23
        return [.35*np.cos(phase), .4*np.sin(phase), .18*np.sin(phase/2), 0., 0., 0., -1.]

    reset_env(env)
    K, _, _ = camera(env.sim)
    def training_views():
        for t in range(48):
            env.step(action(t))
            if t % 3 == 0:
                yield reference_view(env.sim)
    bank = LinkFeatureBank.from_views(training_views(), K)
    records = []
    for i in range(args.count):
        env.seed(args.seed + i + 1)
        reset_env(env)
        K, nominal, base = camera(env.sim)
        target = shift_pose(nominal, args)
        estimator = OnlineExtrinsics(nominal, K)
        install_camera_pose(env.sim, target, base)
        try:
            visible = []
            for t in range(32):
                obs, _, _, _ = env.step(action(t + 5*i + 8))
                xyz, uv = observed_geometry(env.sim, bank, base, obs["robot0_eef_pos"])
                visible.append(int(np.isfinite(uv).all(1).sum()))
                pose = estimator.observe(xyz, uv)
            prior_angle, prior_mm = pose_error(nominal, target)
            angle, mm = pose_error(pose, target)
            records.append(dict(seed=args.seed+i+1, bank_points=len(bank.links), frames=len(visible),
                median_matches=float(np.median(visible)), accepted=estimator.updates,
                nominal_deg=prior_angle, nominal_mm=prior_mm, estimated_deg=angle, estimated_mm=mm))
        finally:
            install_camera_pose(env.sim, nominal, base)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "geometry.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))


def evaluate(args, suite, env, instruction):
    import codecs
    from contextlib import nullcontext
    import torch
    from evaluation.libero.run_eval import LIBERO_DUMMY_ACTION, _camera_keys
    from utils.evaluation_record import EvaluationRecord, validate_server
    from utils.websocket_client_policy import WebsocketClientPolicy
    if args.pipe_model:
        from .pipe import PipeClient
        client = PipeClient([str(args.pipe_model.resolve()), "-m", "residual_vla.delta", "pipe",
            "--checkpoint", str(args.checkpoint), "--adapter", str(args.adapter),
            "--upstream", str(args.upstream)])
    else:
        client = WebsocketClientPolicy("127.0.0.1", args.port, connect_timeout=120)
    meta = client.get_server_metadata()
    validate_server(meta, action_dim=7, execution_horizon=args.chunk)
    keys = _camera_keys(meta)
    enhanced = "geometry_fields" in meta
    if not enhanced and args.mode not in ("fixed", "original"):
        raise ValueError("choose fixed for the upstream baseline server")
    bank = LinkFeatureBank.load(args.bank) if args.mode in ("combined", "anchor", "motion") else None
    # The published initial states use a NumPy float64 array in a torch archive.
    guards = getattr(torch.serialization, "safe_globals", None)
    with guards([np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                 type(np.dtype("float64")), codecs.encode]) if guards else nullcontext():
        starts = suite.get_task_init_states(args.task)
    if args.start + args.count > len(starts):
        raise ValueError("unavailable initial states")
    poses = json.loads(args.poses.read_text()) if args.poses else None
    metadata = dict(suite=args.suite, task=args.task, start=args.start, mode=args.mode,
                    server=meta, seed=args.seed, yaw_deg=args.yaw_deg, camera_x_m=args.camera_x_m,
                    poses=poses, chunk=args.chunk)
    record = EvaluationRecord(args.out, expected=args.count, metadata=metadata)
    budget = {"libero_goal": 300, "libero_spatial": 280, "libero_object": 280, "libero_10": 520}
    try:
        for episode in range(args.start, args.start + args.count):
            reset_env(env)
            obs = env.set_init_state(starts[episode])
            K, nominal, base = camera(env.sim)
            target = np.asarray(poses[str(episode)]) if poses else shift_pose(nominal, args)
            install_camera_pose(env.sim, target, base)
            try:
                estimator = OnlineExtrinsics(nominal, K, args.mode if bank is not None else "combined")
                queue = deque()
                for _ in range(10):
                    obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
                for step in range(budget[args.suite]):
                    tip = np.linalg.solve(base, [*obs["robot0_eef_pos"], 1.])[:3]
                    pose = target if args.mode == "oracle" else nominal
                    if bank is not None:
                        xyz, uv = observed_geometry(env.sim, bank, base, obs["robot0_eef_pos"])
                        pose = estimator.observe(xyz, uv)
                    if not queue:
                        payload = policy_observation(obs, instruction, keys)
                        payload["n_action_steps"] = args.chunk
                        if enhanced:
                            payload.update(tip_xyz=tip, estimated_pose=pose, nominal=nominal,
                                           use_adapter=args.mode != "original",
                                           sampling_seed=args.seed + episode*10000 + step)
                        actions = np.asarray(client.infer(payload)["actions"])
                        if actions.shape != (args.chunk, 7) or not np.isfinite(actions).all():
                            raise ValueError("invalid action chunk")
                        queue.extend(actions)
                    obs, _, done, _ = env.step(queue.popleft())
                    if done:
                        break
                angle, distance = pose_error(pose, target)
                record.episode(episode=episode, success=done, steps=step+1, updates=estimator.updates,
                               camera_deg=float(angle), camera_mm=float(distance))
            finally:
                install_camera_pose(env.sim, nominal, base)
    finally:
        record.close()
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["bank", "export", "eval", "probe"])
    parser.add_argument("--upstream", type=Path, default=Path("upstream/VLA-Delta"))
    parser.add_argument("--suite", default="libero_goal",
                        choices=["libero_goal", "libero_object", "libero_spatial", "libero_10"])
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--demos", type=Path)
    parser.add_argument("--bank", type=Path, default=Path("data/link_bank.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/libero"))
    parser.add_argument("--camera-keys", nargs=2, default=["observation.images.image", "observation.images.image2"])
    parser.add_argument("--yaw-deg", type=float, default=0.)
    parser.add_argument("--camera-x-m", type=float, default=0.)
    parser.add_argument("--poses", type=Path, help="eval JSON mapping initial-state ID to base-to-camera matrix")
    parser.add_argument("--mode", choices=["original", "fixed", "anchor", "motion", "combined", "oracle"], default="combined")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--pipe-model", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/VLA-Delta-libero"))
    parser.add_argument("--adapter", type=Path, default=Path("checkpoints/panda_residual.pt"))
    parser.add_argument("--chunk", type=int, default=10)
    args = parser.parse_args()
    if args.count < 1 or args.start < 0:
        parser.error("invalid rollout range")
    sys.path.insert(0, str(args.upstream.resolve()))
    from evaluation.libero.run_eval import _get_libero_env
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[args.suite]()
    env, instruction = _get_libero_env(suite.get_task(args.task), RES, args.seed)
    try:
        if args.command == "probe":
            geometry_probe(args, env)
        elif args.command == "eval":
            evaluate(args, suite, env, instruction)
        else:
            if args.command == "export":
                args.out.mkdir(parents=True, exist_ok=True)
            prepare_demos(args, env, instruction)
    finally:
        env.close()


if __name__ == "__main__":
    main()
