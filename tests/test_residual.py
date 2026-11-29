from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import torch
from torch import nn

from residual_vla.calibration import OnlineExtrinsics, pose_error, project
from residual_vla.landmarks import LinkFeatureBank
from residual_vla.tabletop import K, NOMINAL, encoders, fk, moved_camera
from residual_vla.transition import DeltaAdapter, PhysicalTransition, normalized_uv


class GeometryTests(unittest.TestCase):
    def test_recovers_pose_and_holds_through_occlusion(self):
        truth = moved_camera(901, 12, 1.1)
        est = OnlineExtrinsics(NOMINAL, K)
        for t in range(8):
            xyz = fk(encoders([.35 + .012*t, .04*np.sin(t), .16]))
            uv = project(xyz, truth, K)
            uv[t % len(uv)] = np.nan
            pose = est.observe(xyz, uv)
        self.assertLess(max(pose_error(pose, truth)), 1e-4)
        np.testing.assert_array_equal(est.observe(xyz, uv*float("nan")), pose)
        self.assertEqual(est.status, "held")

    def test_stationary_difference_and_repeated_landmark_are_unobservable(self):
        truth = moved_camera(42, 10, 1.1)
        for mode in ("motion", "combined"):
            est = OnlineExtrinsics(NOMINAL, K, mode)
            xyz = fk(encoders([.4, 0, .15]))
            if mode == "combined":
                xyz[:] = xyz[0]
            for _ in range(8):
                est.observe(xyz, project(xyz, truth, K))
            np.testing.assert_array_equal(est.pose, NOMINAL)
            self.assertEqual(est.updates, 0)

    def test_analytic_fk_round_trip_and_image_orientation(self):
        p = [.42, .08, .18]
        np.testing.assert_allclose(fk(encoders(p))[-1], p)
        T = np.eye(4)
        np.testing.assert_allclose(project([[0., 0., 1.], [.1, .2, 1.]], T, K),
                                   [K[:2, 2], K[:2, 2] + [29, 58]])
        self.assertTrue(np.isnan(project([0., 0., -1.], T, K)).all())

    def test_natural_features_use_rgb_at_inference(self):
        rng = np.random.default_rng(42)
        rgb = rng.integers(0, 256, (160, 200, 3), dtype=np.uint8)
        Ktest = np.array([[180., 0, 100.], [0., 180., 80.], [0., 0., 1.]])
        T = np.eye(4)
        bank = LinkFeatureBank.from_views([(rgb, np.ones((160, 200)), np.ones((160, 200)),
                                           {1: ("arm", T)}, T)], Ktest)
        shifted = cv2.warpAffine(rgb, np.float32([[1, 0, 5], [0, 1, -3]]), (200, 160))
        xyz, uv = bank.observe(shifted, {"arm": T})
        visible = np.isfinite(uv).all(1)
        self.assertGreater(visible.sum(), 20)
        error = uv[visible] - project(xyz[visible], T, Ktest) - [5, -3]
        self.assertLess(np.median(np.linalg.norm(error, axis=1)), 1)


class TransitionTests(unittest.TestCase):
    def test_lifting_recovers_fk_and_reference_flow(self):
        live = torch.tensor(moved_camera(21, 15, 1.12)).float()[None]
        nominal = torch.tensor(NOMINAL).float()[None]
        tip = torch.tensor([[.38, 0., .18]])
        goal = torch.tensor([[.44, .09, .14]])
        head = PhysicalTransition(3)
        with torch.no_grad():
            head.readout.weight.copy_(torch.eye(3))
            head.readout.bias.zero_()
        query = torch.cat([normalized_uv(goal, live), goal[:, 2:]], 1)[:, None]
        pred, feats = head(query, tip, live, nominal)
        torch.testing.assert_close(feats[:, :3], goal-tip)
        torch.testing.assert_close(feats[:, 5:], normalized_uv(goal, nominal)-normalized_uv(tip, nominal))
        self.assertLess(head.supervision(pred, goal, live).item(), 1e-8)

    def test_frozen_expert_contract_and_gradients(self):
        class Backbone(nn.Module):
            def prepare_inputs(self, batch):
                return batch["queries"]
            def forward(self, queries, compute_vlm_loss):
                return {"backbone_embeddings": queries, "action_expert_cross_attn_mask":
                        torch.ones(queries.shape[:2], dtype=torch.bool)}
        class Expert(nn.Module):
            def prepare_inputs(self, batch):
                return batch
            def forward(self, outputs, batch, progress):
                return {"action_expert_loss": outputs["backbone_embeddings"].mean().square()}
            def get_action(self, outputs, batch, steps):
                return {"action_pred": outputs["backbone_embeddings"].mean(1)}
        model = SimpleNamespace(use_difference_query=True, backbone=Backbone(), action_expert=Expert(),
                                _validate_action_conditioning=lambda outputs, n: None)
        adapter = DeltaAdapter(8)
        T = torch.tensor(NOMINAL).float()[None]
        tip, future = torch.tensor([[.4, 0., .15]]), torch.tensor([[.41, .03, .12]])
        batch = {"input_ids": torch.ones(1, 2), "queries": torch.ones(1, 4, 8)}
        with torch.no_grad():
            adapter.transition.readout.weight.zero_()
            adapter.transition.readout.bias.copy_(torch.tensor([.05, .1, .12]))
        before = adapter.actions(model, batch, tip, T, T)["action_pred"]
        torch.testing.assert_close(before, batch["queries"].mean(1))
        loss = adapter.training_loss(model, batch, tip, T, T, future)
        loss.backward()
        for p in adapter.parameters():
            self.assertGreater(p.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
