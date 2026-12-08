#!/usr/bin/env bash
# Fetch the geometry and licence of NVIDIA SimReady vehicle_bicycle_green_a01 (CC BY 4.0).
# https://huggingface.co/datasets/nvidia/simready-assets/tree/dd1221ce6cb796f5a62dc6534bf9e902c995bfb2/vehicle_bicycle_green_a01
# The USD has one mesh for the entire bicycle. Using uv and OpenUSD, extract its largest
# connected surface, translate the bottom centre to the origin in native metres, and write
# the frame as OBJ. World::load reads its eleven convex collision hulls from frame.xml.
# The frame surface has open edges, so it cannot directly supply a signed distance field.
#
#   scripts/fetch_bicycle_frame.sh [dir=data/bicycle]
set -euo pipefail
REPO=https://huggingface.co/datasets/nvidia/simready-assets/resolve/dd1221ce6cb796f5a62dc6534bf9e902c995bfb2/vehicle_bicycle_green_a01
DIR="${1:-data/bicycle}"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() {
  local sum="$1" url="$2" path="$3"
  if [[ -f "$path" && "$(sha256 "$path")" == "$sum" ]]; then
    return
  fi
  mkdir -p "$(dirname "$path")"
  curl -fsSL -o "$path.part" "$url"
  local got
  got="$(sha256 "$path.part")"
  if [[ "$got" != "$sum" ]]; then
    rm -f "$path.part"
    echo "checksum mismatch for $url: expected $sum, got $got" >&2
    exit 1
  fi
  mv "$path.part" "$path"
}

fetch 9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411 "$REPO/.metadata/LICENSE.txt" "$DIR/LICENSE.txt"
fetch 4b2bd679053025816f5de1a97c4fbd5d6e8e9dbe80223c650416d9e470b3c7d4 "$REPO/simready_usd/payloads/geometries.usd" "$DIR/geometries.usd"

uv run --no-project --python 3.12 --with usd-core==26.11 --with scipy==1.18.1 --with trimesh==5.2.2 python - "$DIR" <<'PYTHON'
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from pxr import Usd, UsdGeom

directory = Path(sys.argv[1])
stage = Usd.Stage.Open(str(directory / "geometries.usd"))
mesh = UsdGeom.Mesh.Get(stage, "/Geometries/body_01_mesh_00/body_01_mesh_00")
points = np.array(mesh.GetPointsAttr().Get())
counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
starts = np.cumsum(counts) - counts
triangles = np.concatenate([indices[starts[:, None] + [0, 1, 2]],
                            indices[starts[counts == 4, None] + [0, 2, 3]]])
bicycle = trimesh.Trimesh(points, triangles)
frame = max(bicycle.split(only_watertight=False, repair=False), key=lambda part: part.area)
np.testing.assert_allclose(frame.extents, [0.911039, 0.160776, 0.542608], atol=1e-5)
datum = [frame.bounds[:, 0].mean(), frame.bounds[:, 1].mean(), frame.bounds[0, 2]]

# Assign whole triangles to the nearest tube axis, so every source triangle is inside a hull.
axes = [
    ([-.235, 0, .688], [.318, 0, .775]), ([-.106, 0, .277], [.330, 0, .720]),
    ([-.106, 0, .277], [-.244, 0, .740]), ([.351, 0, .689], [.318, 0, .797]),
    ([-.105, -.044, .278], [-.105, .044, .278]),
]
for side in [-1, 1]:
    axes.extend([
        ([-.515, side * .067, .332], [-.231, side * .012, .693]),
        ([-.518, side * .068, .326], [-.107, side * .033, .274]),
        ([-.528, side * .068, .290], [-.514, side * .068, .337]),
    ])
distances = []
for start, end in axes:
    axis = np.subtract(end, start)
    offset = frame.triangles_center - start
    along = np.clip((offset @ axis) / (axis @ axis), 0, 1)
    distances.append(np.linalg.norm(offset - along[:, None] * axis, axis=1))
groups = np.argmin(distances, axis=0)
frame.apply_translation(-np.array(datum))
root = ET.Element("mujoco", model="bicycle_frame")
asset = ET.SubElement(root, "asset")
world = ET.SubElement(root, "worldbody")
frame.export(directory / "frame.obj")
ET.SubElement(asset, "mesh", name="frame", file="frame.obj", inertia="shell")
ET.SubElement(world, "geom", type="mesh", mesh="frame", group="2", contype="0", conaffinity="0")
for i in range(len(axes)):
    hull = trimesh.convex.convex_hull(frame.vertices[frame.faces[groups == i]].reshape(-1, 3))
    name = f"tube{i}"
    hull.export(directory / f"{name}.obj")
    ET.SubElement(asset, "mesh", name=name, file=f"{name}.obj")
    ET.SubElement(world, "geom", name=name, type="mesh", mesh=name)
ET.indent(root)
ET.ElementTree(root).write(directory / "frame.xml")
PYTHON
echo "Bicycle frame in $DIR/frame.xml (NVIDIA, CC BY 4.0, see $DIR/LICENSE.txt)"
