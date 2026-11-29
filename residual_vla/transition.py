"""A difference-query readout in rectified camera coordinates and base height."""
import torch
from torch import nn
from torch.nn import functional as F


def normalized_uv(points, pose):
    camera = (pose[:, :3, :3] @ points.unsqueeze(-1)).squeeze(-1) + pose[:, :3, 3]
    return camera[:, :2] / camera[:, 2:].clamp_min(1e-4)


class PhysicalTransition(nn.Module):
    """Predict a future robot landmark along an image ray with learned metric height."""

    def __init__(self, hidden):
        super().__init__()
        self.readout = nn.Linear(hidden, 3)

    def forward(self, queries, xyz, pose, nominal):
        uvz = self.readout(queries.float().mean(1))
        ray = F.pad(uvz[:, :2], (0, 1), value=1)
        inverse_rotation = pose[:, :3, :3].transpose(1, 2)
        direction = (inverse_rotation @ ray.unsqueeze(-1)).squeeze(-1)
        center = -(inverse_rotation @ pose[:, :3, 3:4]).squeeze(-1)
        dz = direction[:, 2:3]
        scale = (uvz[:, 2:3] - center[:, 2:3]) / torch.where(
            dz.abs() > 1e-3, dz, torch.ones_like(dz))
        valid = (dz.abs() > 1e-3) & (scale > 0.02) & (scale < 5)
        goal = torch.where(valid, center + scale * direction, xyz)
        live_flow = uvz[:, :2] - normalized_uv(xyz, pose)
        reference_flow = normalized_uv(goal, nominal) - normalized_uv(xyz, nominal)
        features = torch.cat([goal - xyz, live_flow, reference_flow], dim=1)
        return uvz, torch.where(valid, features, torch.zeros_like(features))

    @staticmethod
    def supervision(uvz, future_xyz, pose):
        target = torch.cat([normalized_uv(future_xyz, pose), future_xyz[:, 2:3]], dim=1)
        return F.smooth_l1_loss(uvz, target, beta=0.02)


class DeltaAdapter(nn.Module):
    """Adapter for ZR0Model's direct-action path at upstream commit 446a2bf."""

    def __init__(self, hidden):
        super().__init__()
        self.transition = PhysicalTransition(hidden)
        self.feedback = nn.Linear(7, hidden, bias=False)
        nn.init.zeros_(self.feedback.weight)

    def conditioned(self, model, batch, xyz, pose, nominal):
        if not model.use_difference_query:
            raise ValueError("a VLA-Delta difference-query checkpoint is required")
        with torch.no_grad():
            inputs = model.backbone.prepare_inputs(batch)
            outputs = model.backbone(inputs, compute_vlm_loss=False)
        model._validate_action_conditioning(outputs, batch["input_ids"].shape[0])
        queries = outputs["backbone_embeddings"]
        xyz, pose, nominal = [x.to(queries.device, torch.float32) for x in (xyz, pose, nominal)]
        pred, features = self.transition(queries, xyz, pose, nominal)
        outputs["backbone_embeddings"] = queries + self.feedback(features).to(queries.dtype)[:, None]
        return outputs, pred

    def training_loss(self, model, batch, xyz, pose, nominal, future_xyz, progress=0.0):
        outputs, uvz = self.conditioned(model, batch, xyz, pose, nominal)
        expert = model.action_expert
        result = expert(outputs, expert.prepare_inputs(batch), progress)
        physical_loss = self.transition.supervision(uvz, future_xyz.to(uvz), pose.to(uvz))
        return result["action_expert_loss"] + physical_loss

    @torch.inference_mode()
    def actions(self, model, batch, xyz, pose, nominal, steps=5):
        outputs, _ = self.conditioned(model, batch, xyz, pose, nominal)
        expert = model.action_expert
        return expert.get_action(outputs, expert.prepare_inputs(batch), steps)
