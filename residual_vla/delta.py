"""Train or serve the residual transition adapter with the official LIBERO checkpoint."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import torch

from .calibration import OnlineExtrinsics
from .transition import DeltaAdapter


def camera_geometry(xyz, pose, nominal):
    arrays = [np.array(a, dtype=np.float32, copy=True) for a in (xyz, pose, nominal)]
    for a, shape in zip(arrays, [(3,), (4, 4), (4, 4)]):
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"invalid geometry, expected finite {shape}")
    return [torch.from_numpy(a).unsqueeze(0) for a in arrays]


def prepare(policy, obs, actions=None):
    from utils.load_training_dataset import custom_collate_fn, prepare_action_expert_inputs_cpu
    sample = {"task": str(obs["task"]),
              "observation.state": torch.tensor(obs["observation.state"], dtype=torch.float32).reshape(1, -1)}
    if sample["observation.state"].shape[1] != policy.state_dim:
        raise ValueError("state does not match the checkpoint")
    for key in policy.camera_keys:
        im = np.asarray(obs[key])
        if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8:
            raise ValueError(f"expected one HWC uint8 RGB image for {key}")
        sample[key] = policy.to_tensor(im if im.flags.writeable else im.copy()).unsqueeze(0)
    horizon = policy.model.action_expert_config.action_horizon
    if actions is not None:
        if actions.shape != (horizon, policy.action_dim) or not np.isfinite(actions).all():
            raise ValueError("demonstration action chunk has the wrong shape or a nonfinite value")
        sample["action"] = torch.as_tensor(actions).float()
        sample["action_is_pad"] = torch.zeros(horizon, dtype=torch.bool)
    action_inputs = prepare_action_expert_inputs_cpu(sample, policy.normalization_stats,
        policy.max_pad_state_and_action_length, policy.use_quantile, horizon, policy.action_dim)
    batch = custom_collate_fn([{**action_inputs, **policy._prepare_vl_inputs(sample),
                                "sub_task_flag": torch.tensor(0)}])
    return {k: v.to(policy.device) for k, v in batch.items()}


class ResidualPolicy:
    """Stateless server. The client owns its episode-local estimator at control rate."""

    def __init__(self, policy, adapter):
        self.policy = policy
        self.adapter = adapter

    @torch.inference_mode()
    def infer(self, obs):
        from utils.dataset_spec import denormalize_actions
        p = self.policy
        steps = obs["n_action_steps"]
        if type(steps) is not int or not 1 <= steps <= p.model.action_expert_config.action_horizon:
            raise ValueError("invalid action chunk length")
        batch = prepare(p, obs)
        seed = obs.get("sampling_seed")
        device = torch.device(p.device)
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices) if seed is not None else nullcontext():
            if seed is not None:
                torch.manual_seed(int(seed))
            if obs.get("use_adapter", True):
                geometry = camera_geometry(obs["tip_xyz"], obs["estimated_pose"], obs["nominal"])
                result = self.adapter.actions(p.model, batch, *geometry, steps=p.num_denoised_steps)
            else:
                result = p.model.get_action_direct(batch, p.num_denoised_steps)
        chunk = result["action_pred"][0, :steps]
        return {"actions": denormalize_actions(chunk, p.dataset_spec).tolist()}


def episode_samples(episode, policy):
    """One synchronized NPZ per demonstration. Future FK appears only in the label."""
    horizon = policy.model.action_expert_config.action_horizon
    xyz, uv = episode["xyz"], episode["uv"]
    estimator = OnlineExtrinsics(episode["nominal"], episode["K"])
    state, actions = episode["state"], episode["action"]
    tip = int(episode["tip_index"].item())
    cameras = {key: episode[key] for key in policy.camera_keys}
    instruction = str(episode["task"].item())
    if not -xyz.shape[1] <= tip < xyz.shape[1]:
        raise ValueError("invalid FK tip index")
    if len(actions) not in (len(xyz)-1, len(xyz)) or any(
            len(a) != len(xyz) for a in [uv, state, *cameras.values()]):
        raise ValueError("episode arrays have inconsistent frame counts")
    for t in range(len(xyz) - horizon):
        pose = estimator.observe(xyz[t], uv[t])
        obs = {key: frames[t] for key, frames in cameras.items()}
        obs.update({"task": instruction, "observation.state": state[t]})
        geometry = camera_geometry(xyz[t, tip], pose, episode["nominal"])
        label = torch.as_tensor(xyz[t + horizon, tip], dtype=torch.float32)[None]
        if not torch.isfinite(label).all():
            raise ValueError("nonfinite future FK label")
        yield prepare(policy, obs, actions[t:t+horizon]), geometry, label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "serve", "pipe"])
    parser.add_argument("--upstream", type=Path, default=Path("upstream/VLA-Delta"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--episodes", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, help="cap total optimizer updates for a smoke run")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "pipe":
        wire = sys.stdout.buffer
        sys.stdout = sys.stderr
    root = args.upstream.resolve()
    files = sorted(args.episodes.glob("*.npz")) if args.episodes else []
    if args.command == "train" and (not files or args.epochs < 1
                                    or (args.max_steps is not None and args.max_steps < 1)):
        parser.error("training requires demonstration NPZ files and positive epochs")
    sys.path[:0] = [str(root), str(root / "lerobot")]
    from utils.runtime_config import configure_datasets
    configure_datasets(str(root / "dataset2feature.yaml"))
    from policies.reasoning_vla_policy import ZR0Policy
    torch.manual_seed(731)
    policy = ZR0Policy(dataset_entry="libero_wo_ecot_pt", ckpt_dir=str(args.checkpoint.resolve()),
        inference_mode="direct_action", window_size=1, device=args.device, compile_model=False,
        stats_file=str(root / "stats/demo_libero/meta/stats.json"))
    policy.model.requires_grad_(False).eval()
    adapter = DeltaAdapter(policy.model.action_expert_config.vlm_output_embedding_dim).to(args.device)
    if args.command == "train":
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=3e-4)
        updates = 0
        for epoch in range(args.epochs):
            total, count = 0., 0
            for path in files:
                with np.load(path, allow_pickle=False) as episode:
                    for batch, geometry, label in episode_samples(episode, policy):
                        optimizer.zero_grad(set_to_none=True)
                        loss = adapter.training_loss(policy.model, batch, *geometry, label)
                        if not torch.isfinite(loss):
                            raise ValueError(f"nonfinite loss in {path}")
                        loss.backward()
                        optimizer.step()
                        total += loss.item()
                        count += 1
                        updates += 1
                        if updates == args.max_steps:
                            break
                if updates == args.max_steps:
                    break
            if count == 0:
                raise ValueError("every demonstration is shorter than the action horizon")
            print(f"epoch {epoch+1} samples {count} mean_loss {total/count:.6f}", flush=True)
            args.adapter.parent.mkdir(parents=True, exist_ok=True)
            temp = args.adapter.with_suffix(args.adapter.suffix + ".tmp")
            torch.save(adapter.state_dict(), temp)
            temp.replace(args.adapter)
            if updates == args.max_steps:
                break
    else:
        from utils.websocket_server_policy import WebsocketPolicyServer
        from utils.dataset_manifest import dataset_spec_to_manifest
        adapter.load_state_dict(torch.load(args.adapter, weights_only=True, map_location=args.device))
        metadata = {"action_dimension": policy.action_dim,
                    "action_horizon": policy.model.action_expert_config.action_horizon,
                    "dataset": dataset_spec_to_manifest(policy.dataset_spec, "action"),
                    "geometry_fields": ["tip_xyz", "estimated_pose", "nominal"]}
        runner = ResidualPolicy(policy, adapter.eval())
        if args.command == "pipe":
            from .pipe import read, write
            write(wire, metadata)
            while True:
                try:
                    obs = read(sys.stdin.buffer)
                except EOFError:
                    return
                write(wire, runner.infer(obs))
        WebsocketPolicyServer(runner, "127.0.0.1",
                              args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
