"""Learn link-fixed ORB landmarks from nominal RGB-D; match ordinary RGB at runtime."""
import cv2
import numpy as np


class LinkFeatureBank:
    def __init__(self, descriptors, links, local_xyz):
        self.descriptors = np.ascontiguousarray(descriptors, dtype=np.uint8)
        self.links = np.asarray(links, dtype=str)
        self.local_xyz = np.asarray(local_xyz, dtype=float)
        if len(self.links) < 6 or self.local_xyz.shape != (len(self.links), 3):
            raise ValueError("insufficient reference robot features")
        if self.descriptors.shape != (len(self.links), 32):
            raise ValueError("invalid ORB descriptors")
        self.orb = cv2.ORB_create(nfeatures=1200, fastThreshold=7, edgeThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    @classmethod
    def from_views(cls, views, K, limit=480):
        """Each offline view contains RGB, optical depth, body labels and camera poses."""
        orb = cv2.ORB_create(nfeatures=1200, fastThreshold=7, edgeThreshold=10)
        records = {}
        for rgb, depth, body_ids, bodies, camera_from_world in views:
            keys, desc = orb.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
            for kp, descriptor in zip(keys, desc if desc is not None else []):
                x, y = np.rint(kp.pt).astype(int)
                body = body_ids[y, x]
                if body not in bodies or not np.isfinite(depth[y, x]):
                    continue
                # Exclude silhouettes and depth discontinuities from the template.
                if not np.all(body_ids[y-2:y+3, x-2:x+3] == body):
                    continue
                name, world_from_body = bodies[body]
                ray = np.linalg.solve(K, [*kp.pt, 1.])
                camera_xyz = np.append(ray * depth[y, x], 1.)
                local = np.linalg.solve(camera_from_world @ world_from_body, camera_xyz)[:3]
                cell = (name, *np.floor(local / .006).astype(int))
                if cell not in records or kp.response > records[cell][0]:
                    records[cell] = kp.response, descriptor, name, local
        values = sorted(records.values(), key=lambda r: -r[0])[:limit]
        return cls([v[1] for v in values], [v[2] for v in values], [v[3] for v in values])

    def observe(self, rgb, link_transforms):
        transforms = np.stack([link_transforms[name] for name in self.links])
        xyz = (transforms[:, :3, :3] @ self.local_xyz[:, :, None])[:, :, 0] + transforms[:, :3, 3]
        uv = np.full((len(xyz), 2), np.nan)
        keypoints, desc = self.orb.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        if desc is not None and len(desc) >= 2:
            pairs = self.matcher.knnMatch(self.descriptors, desc, k=2)
            reverse = self.matcher.match(desc, self.descriptors)
            for first, second in pairs:
                if (first.distance < .75 * second.distance and first.distance <= 45
                        and reverse[first.trainIdx].trainIdx == first.queryIdx):
                    uv[first.queryIdx] = keypoints[first.trainIdx].pt
        return xyz, uv

    def save(self, path):
        np.savez_compressed(path, descriptors=self.descriptors, links=self.links, local_xyz=self.local_xyz)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["descriptors"], data["links"], data["local_xyz"])
