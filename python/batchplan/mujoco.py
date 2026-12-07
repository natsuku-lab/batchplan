"""Measurements from a running MuJoCo simulation."""

from collections.abc import Collection
from dataclasses import dataclass
from math import atan2
from typing import NamedTuple

import mujoco
import numpy as np

from batchplan import Pose


class GraspDrift(NamedTuple):
    """Motion of the object in the hand frame between two observations."""

    translation: float  # meters
    rotation: float  # radians


@dataclass(frozen=True)
class GraspObservation:
    """Pad contacts and object pose measured at one instant."""

    body: str
    site: str
    touching: frozenset[str]
    object_in_hand: Pose

    def drift_from(self, earlier: "GraspObservation") -> GraspDrift:
        """Distance and shortest angle the object moved relative to the same hand site."""
        if self.body != earlier.body or self.site != earlier.site:
            raise ValueError("grasp drift needs the same object body and hand site")
        delta = earlier.object_in_hand.inverse().mul_pose(self.object_in_hand)
        q = delta.rotation
        angle = 2 * atan2(np.linalg.norm(q[:3]), abs(q[3]))
        return GraspDrift(float(np.linalg.norm(delta.position)), angle)


def observe_grasp(
    data: mujoco.MjData, *, body: str, site: str, pads: Collection[str]
) -> GraspObservation:
    """Read the object's pose in the site's frame and the supplied pad geoms touching it.

    Reads current poses and active rigid contact constraints, including contacts on descendants
    of the object body. Call after mj_forward with the configuration to measure. Each pad is a
    MuJoCo geom name. A simulator contact margin can activate a constraint at positive distance.
    """
    model = data.model
    target = data.body(body)
    if target.id == 0:
        raise ValueError("grasp observation needs an object body other than the world")
    frame = data.site(site)
    world_from_hand = frame.xmat.reshape(3, 3)
    position = world_from_hand.T @ (target.xpos - frame.xpos)
    rotation = world_from_hand.T @ target.xmat.reshape(3, 3)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())

    names = {model.geom(name).id: name for name in pads}
    contacts = data.contact
    pairs = contacts.geom
    active = contacts.efc_address >= 0
    touching: set[str] = set()
    for pad_col, other_col in ((0, 1), (1, 0)):
        hits = active & np.isin(pairs[:, pad_col], list(names)) & (pairs[:, other_col] >= 0)
        for pair in pairs[hits]:
            other = model.geom_bodyid[pair[other_col]]
            while other and other != target.id:
                other = model.body_parentid[other]
            if other == target.id:
                touching.add(names[pair[pad_col]])
    return GraspObservation(
        body, site, frozenset(touching), Pose(position, quat, scalar_first=True)
    )
