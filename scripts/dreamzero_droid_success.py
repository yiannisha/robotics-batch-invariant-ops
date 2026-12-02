"""Candidate custom released-placement metric for the official DROID scenes.

The official simulator has no success predicate. This conservative metric
requires the target mesh footprint inside the opening, its center below the
rim, no penetration below the cavity floor, an upright/settled receptacle,
settled target, and an open gripper for 15 consecutive control frames.
Geometry includes authored scene offsets. Actual simulator fixtures must pass
before this candidate can be used in a success campaign.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


SPEC = {
    1: {"opening": "circle", "radius": .072, "center_xy": [0., 0.], "floor_z": -.024, "rim_z": .027},
    2: {"opening": "circle", "radius": .038, "center_xy": [-.01185, .0001], "floor_z": -.036, "rim_z": .040},
    3: {"opening": "rectangle", "half_xy": [.138, .089], "center_xy": [0., 0.], "floor_z": -.066, "rim_z": .068},
}


def rotation(quaternion_wxyz):
    q = np.asarray(quaternion_wxyz, dtype=np.float64)
    return Rotation.from_quat(q[[1, 2, 3, 0]])


class DroidPlacementScorer:
    name = "custom_droid_released_mesh_placement_v1_candidate"
    consecutive_frames_required = 15

    def __init__(self, scene: int, geometry: dict | Path):
        self.scene = scene
        self.spec = SPEC[scene]
        if isinstance(geometry, Path):
            geometry = json.loads(geometry.read_text())
        self.geometry = geometry[str(scene)]
        self.points = np.asarray(self.geometry["target"]["body_local_hull_points"], dtype=np.float64)
        self.nominal_receptacle = rotation(self.geometry["container"]["nominal_quaternion_wxyz"])
        self.reset()

    def reset(self):
        self.consecutive = 0
        self.success = False

    def frame(self, target_pose, target_velocity, container_pose, container_velocity, gripper_fraction):
        tp, tv, cp, cv = [np.asarray(x, dtype=np.float64).reshape(-1) for x in
                          (target_pose, target_velocity, container_pose, container_velocity)]
        assert tp.shape == cp.shape == (7,) and tv.shape == cv.shape == (6,)
        assert all(np.isfinite(x).all() for x in (tp, tv, cp, cv)) and np.isfinite(gripper_fraction)
        tr, cr = rotation(tp[3:]), rotation(cp[3:])
        cavity = cr * self.nominal_receptacle.inv()
        points = cavity.inv().apply(tr.apply(self.points) + tp[:3] - cp[:3])
        relative_xy = points[:, :2] - np.asarray(self.spec["center_xy"])
        if self.spec["opening"] == "circle":
            extent = float(np.linalg.norm(relative_xy, axis=1).max())
            footprint_inside = extent <= self.spec["radius"]
        else:
            extent = np.abs(relative_xy).max(axis=0)
            footprint_inside = bool(np.all(extent <= self.spec["half_xy"]))
            extent = extent.tolist()
        center_z = float((points[:, 2].max() + points[:, 2].min()) / 2)
        min_z = float(points[:, 2].min())
        upright = float(cavity.apply([0., 0., 1.])[2])
        checks = {
            "footprint_inside_opening": bool(footprint_inside),
            "center_below_rim": center_z <= self.spec["rim_z"] - .003,
            "above_cavity_floor": min_z >= self.spec["floor_z"] - .003,
            "container_upright": bool(upright >= np.cos(np.deg2rad(15.))),
            "target_settled": bool(np.linalg.norm(tv[:3]) <= .01 and np.linalg.norm(tv[3:]) <= .1),
            "container_settled": bool(np.linalg.norm(cv[:3]) <= .01 and np.linalg.norm(cv[3:]) <= .1),
            "gripper_open": bool(gripper_fraction <= .1),
        }
        eligible = all(checks.values())
        self.consecutive = self.consecutive + 1 if eligible else 0
        self.success = self.success or self.consecutive >= self.consecutive_frames_required
        return {"checks": checks, "eligible": eligible, "consecutive": self.consecutive,
                "success": self.success, "footprint_extent": extent, "center_z": center_z,
                "lowest_mesh_z": min_z, "upright_cosine": upright}
