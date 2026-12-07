# The part of MuJoCo's Python API that `batchplan.mujoco` and the oracle use, typed for
# basedpyright: MuJoCo ships no stubs. Kept by hand; widen it as the code calls more of MuJoCo.
from typing import final

import numpy as np
from numpy.typing import NDArray

_Floats = NDArray[np.float64]
_Ints = NDArray[np.int32]

@final
class _Option:
    timestep: float

@final
class _Named:
    """A model's joint, body, site, geom or actuator, by name or id."""

    id: int
    name: str
    qposadr: _Ints
    dofadr: _Ints
    mocapid: _Ints

@final
class _Placed:
    """A body or site of the simulation's state: where it is now."""

    id: int
    xpos: _Floats
    xmat: _Floats

@final
class _Contact:
    geom1: int
    geom2: int
    dist: float

@final
class _Contacts:
    """The active contacts, one per item, and as arrays with a row per contact."""

    geom: _Ints
    efc_address: _Ints
    def __getitem__(self, k: int, /) -> _Contact: ...

@final
class MjModel:
    name_jntadr: NDArray[np.int32]
    mesh_vert: NDArray[np.float32] | NDArray[np.float64]
    geom_size: NDArray[np.float64]
    mesh_vertnum: NDArray[np.int32]
    mesh_vertadr: NDArray[np.int32]
    geom_dataid: NDArray[np.int32]
    geom_conaffinity: NDArray[np.int32]
    geom_contype: NDArray[np.int32]
    geom_type: NDArray[np.int32]
    name_geomadr: NDArray[np.int32]
    name_bodyadr: NDArray[np.int32]
    names: bytes
    ngeom: int
    @staticmethod
    def from_xml_path(filename: str) -> MjModel: ...
    opt: _Option
    nu: int
    nbody: int
    qpos0: _Floats
    geom_bodyid: _Ints
    body_rootid: _Ints
    body_parentid: _Ints
    jnt_bodyid: _Ints
    actuator_trntype: _Ints
    actuator_trnid: _Ints
    actuator_biasprm: _Floats
    def joint(self, name: str | int, /) -> _Named: ...
    def body(self, name: str | int, /) -> _Named: ...
    def site(self, name: str | int, /) -> _Named: ...
    def geom(self, name: str | int, /) -> _Named: ...
    def actuator(self, name: str | int, /) -> _Named: ...

@final
class MjData:
    geom_xmat: NDArray[np.float64]
    geom_xpos: NDArray[np.float64]
    def __init__(self, model: MjModel, /) -> None: ...
    model: MjModel
    qpos: _Floats
    qvel: _Floats
    ctrl: _Floats
    xpos: _Floats
    xquat: _Floats
    xmat: _Floats
    site_xpos: _Floats
    site_xmat: _Floats
    mocap_pos: _Floats
    ncon: int
    contact: _Contacts
    def body(self, name: str | int, /) -> _Placed: ...
    def site(self, name: str | int, /) -> _Placed: ...

@final
class mjtTrn:
    mjTRN_JOINT: int

def mj_forward(m: MjModel, d: MjData, /) -> None: ...
def mj_step(m: MjModel, d: MjData, /, nstep: int = 1) -> None: ...
def mj_resetData(m: MjModel, d: MjData, /) -> None: ...
def mju_mat2Quat(quat: _Floats, mat: _Floats, /) -> None: ...
