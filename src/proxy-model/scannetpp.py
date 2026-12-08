"""ScanNet++ scenes pulled by pull.sh: undistorted DSLR photos, poses, mesh depth, panoramas.

- DSLR photos are fisheye (OPENCV_FISHEYE, 1752x1168). They are undistorted to a pinhole camera
  of OUT_HW with a OUT_HFOV horizontal field of view, close to DL3DV's (96 degrees).
- Poses come from dslr/nerfstudio/transforms.json (`frames` and the off-path `test_frames`).
  Its world is the mesh's with nerfstudio's COLMAP swap applied (x and y swapped, z negated, as
  its aabb_range against the mesh's bounds shows), and its cameras use OpenGL axes. Both are
  undone, so poses are OpenCV cameras in the laser-scan mesh's world.
- Depth is the laser-scan mesh (scans/mesh_aligned_0.05.ply) rasterised (geometry.rasterize_depth).
- Panoramas (panocam/resized_*): RGB, depth (mm), and per-pixel azimuth and elevation
  (milliradians), with scanner poses in scans/scanner_poses.json.

Check a scene (writes a sheet): uv run python src/proxy-model/scannetpp.py <scene_id> [out.png]
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from geometry import DEV, rasterize_depth  # noqa: E402

ROOT = Path("/mnt/data/nathan.reilly/datasets/scannetpp/data")
OUT_HW = (640, 960)
OUT_HFOV = 90.0
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
NS_TO_MESH = np.array([[0.0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])   # its own inverse


@dataclass
class Scene:
    sid: str
    names: list[str]          # photo file names
    is_test: np.ndarray       # off-path test photos
    c2w: np.ndarray           # (n, 4, 4) OpenCV
    K: np.ndarray             # pinhole intrinsics at OUT_HW
    fisheye: dict             # fx, fy, cx, cy, k1..k4 of the source photos
    _grid: torch.Tensor | None = None
    _mesh: tuple | None = None
    _depth_cache: dict = field(default_factory=dict)

    @property
    def hw(self):
        return OUT_HW

    def image(self, i: int) -> np.ndarray:
        src = np.array(Image.open(ROOT / self.sid / "dslr" / "resized_images" / self.names[i]).convert("RGB"))
        if self._grid is None:
            self._grid = _undistort_grid(self.fisheye, src.shape[:2], self.K, OUT_HW)
        t = torch.as_tensor(src, device=DEV).permute(2, 0, 1)[None].float()
        out = torch.nn.functional.grid_sample(t, self._grid, mode="bilinear", align_corners=False)
        return out[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()

    def mesh(self):
        if self._mesh is None:
            v, f = read_mesh(ROOT / self.sid / "scans" / "mesh_aligned_0.05.ply")
            self._mesh = (torch.as_tensor(v, device=DEV), torch.as_tensor(f, device=DEV, dtype=torch.long))
        return self._mesh

    def depth(self, i: int, scale: float = 0.5) -> np.ndarray:
        """Mesh depth at frame i, rasterised at scale x OUT_HW and upsampled (nearest) to OUT_HW."""
        if i not in self._depth_cache:
            H, W = OUT_HW
            h, w = int(H * scale), int(W * scale)
            Ks = self.K * np.array([[scale], [scale], [1.0]])
            d = rasterize_depth(*self.mesh(), self.c2w[i], Ks, (h, w))
            d = torch.nn.functional.interpolate(torch.as_tensor(d)[None, None], size=(H, W), mode="nearest")[0, 0].numpy()
            self._depth_cache[i] = d
        return self._depth_cache[i]


def available(sid: str) -> bool:
    p = ROOT / sid
    return (p / "dslr" / "nerfstudio" / "transforms.json").exists() and (p / "scans" / "mesh_aligned_0.05.ply").exists()


def load(sid: str) -> Scene:
    t = json.loads((ROOT / sid / "dslr" / "nerfstudio" / "transforms.json").read_text())
    frames = [(f, False) for f in t["frames"] if not f.get("is_bad")] + [(f, True) for f in t.get("test_frames", []) if not f.get("is_bad")]
    # some scenes list test photos the release withholds: keep only photos that exist
    have = {p.name for p in (ROOT / sid / "dslr" / "resized_images").iterdir()}
    frames = [(f, test) for f, test in frames if f["file_path"] in have]
    names = [f["file_path"] for f, _ in frames]
    c2w = np.stack([NS_TO_MESH @ np.array(f["transform_matrix"]) @ GL_TO_CV for f, _ in frames])
    H, W = OUT_HW
    f_out = (W / 2) / np.tan(np.radians(OUT_HFOV / 2))
    K = np.array([[f_out, 0, W / 2], [0, f_out, H / 2], [0, 0, 1]])
    fisheye = {k: t[k] for k in ("fl_x", "fl_y", "cx", "cy", "k1", "k2", "k3", "k4")}
    return Scene(sid, names, np.array([test for _, test in frames]), c2w, K, fisheye)


def _undistort_grid(fe: dict, src_hw, K: np.ndarray, out_hw) -> torch.Tensor:
    """grid_sample grid mapping each output pinhole pixel to the fisheye source image."""
    H, W = out_hw
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    x = (uu + 0.5 - K[0, 2]) / K[0, 0]
    y = (vv + 0.5 - K[1, 2]) / K[1, 1]
    r = np.sqrt(x * x + y * y)
    th = np.arctan(r)
    thd = th * (1 + fe["k1"] * th**2 + fe["k2"] * th**4 + fe["k3"] * th**6 + fe["k4"] * th**8)
    s = np.where(r > 1e-9, thd / np.maximum(r, 1e-9), 1.0)
    us = fe["fl_x"] * x * s + fe["cx"]
    vs = fe["fl_y"] * y * s + fe["cy"]
    sh, sw = src_hw
    g = np.stack([us / sw * 2 - 1, vs / sh * 2 - 1], -1)
    return torch.as_tensor(g, device=DEV, dtype=torch.float32)[None]


def read_mesh(path: Path):
    """Vertices (n, 3) and triangles (m, 3) of a binary little-endian PLY with xyz(+rgb) vertices
    and triangle faces."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        lines = header.splitlines()
        nv = int(next(l for l in lines if l.startswith(b"element vertex")).split()[-1])
        nf = int(next(l for l in lines if l.startswith(b"element face")).split()[-1])
        vprops = []
        in_v = False
        for l in lines:
            if l.startswith(b"element vertex"):
                in_v = True
            elif l.startswith(b"element"):
                in_v = False
            elif in_v and l.startswith(b"property"):
                t, name = l.split()[1].decode(), l.split()[2].decode()
                vprops.append((name, {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}[t]))
        v = np.frombuffer(f.read(nv * np.dtype(vprops).itemsize), dtype=vprops, count=nv)
        fdt = np.dtype([("n", "u1"), ("i", "<i4", (3,))])
        fa = np.frombuffer(f.read(nf * fdt.itemsize), dtype=fdt, count=nf)
    if not (fa["n"] == 3).all():
        raise ValueError(f"{path}: non-triangle faces")
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32), fa["i"].astype(np.int64)


# ------------------------------------------------------------------ panoramas

def pano_ids(sid: str) -> list[int]:
    """Panorama numbers present (numbering can have gaps); panorama k uses scanner pose k."""
    d = ROOT / sid / "panocam" / "resized_images"
    return sorted(int(p.stem) for p in d.glob("*.jpg")) if d.exists() else []


def pano_mesh_distance(sid: str, k: int, tree, convention: str = "polar_z", n: int = 3000) -> float:
    """Median distance (m) from panorama k's back-projected pixels to the mesh (a KD-tree of its
    vertices), using scanner pose k: the check that the panorama, its pose and the mesh agree."""
    _, pd, az, el = read_pano(sid, k)
    yy, xx = np.nonzero(pd > 0)
    if len(yy) == 0:
        return float("inf")
    pick = np.random.default_rng(0).choice(len(yy), min(n, len(yy)), replace=False)
    d = pano_directions(az, el, convention)[yy[pick], xx[pick]] * pd[yy[pick], xx[pick], None]
    P = scanner_poses(sid)[k]
    return float(np.median(tree.query(d @ P[:3, :3].T + P[:3, 3])[0]))


def read_pano(sid: str, k: int):
    """RGB (h, w, 3), depth (m), azimuth and elevation (rad) of panorama k; 0 depth where invalid."""
    p = ROOT / sid / "panocam"
    rgb = np.array(Image.open(p / "resized_images" / f"{k}.jpg").convert("RGB"))
    depth = np.array(Image.open(p / "resized_depth" / f"{k}.png")).astype(np.float32) / 1000
    az = np.array(Image.open(p / "resized_azim" / f"{k}.png")).astype(np.float32) / 1000
    el = np.array(Image.open(p / "resized_elev" / f"{k}.png")).astype(np.float32) / 1000
    return rgb, depth, az, el


def scanner_poses(sid: str) -> np.ndarray:
    return np.array(json.loads((ROOT / sid / "scans" / "scanner_poses.json").read_text()))


def pano_directions(az: np.ndarray, el: np.ndarray, convention: str) -> np.ndarray:
    """Unit ray directions (h, w, 3) in the scanner frame for candidate conventions."""
    if convention == "polar_z":        # el = angle from +z
        return np.stack([np.sin(el) * np.cos(az), np.sin(el) * np.sin(az), np.cos(el)], -1)
    if convention == "polar_-z":       # el = angle from -z
        return np.stack([np.sin(el) * np.cos(az), np.sin(el) * np.sin(az), -np.cos(el)], -1)
    if convention == "elev_z":         # el = elevation above the xy plane, offset so 0 is down
        e = el - np.pi / 2
        return np.stack([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)], -1)
    raise ValueError(convention)


def _check(sid: str, out: Path):
    import matplotlib.pyplot as plt
    from geometry import reprojection_error, visibility, warp_colours
    sc = load(sid)
    up = np.array([0, 0, 1.0])
    # a pair about 20 degrees apart in yaw, close in position
    a = len(sc.names) // 3
    yaw = lambda c: np.degrees(np.arctan2(c[1, 2], c[0, 2]))
    best, bi = 1e9, None
    for j in range(len(sc.names)):
        if j == a:
            continue
        dy = abs((yaw(sc.c2w[j]) - yaw(sc.c2w[a]) + 180) % 360 - 180)
        dt = np.linalg.norm(sc.c2w[j][:3, 3] - sc.c2w[a][:3, 3])
        score = abs(dy - 20) + 20 * dt
        if score < best:
            best, bi = score, j
    b = bi
    ia, ib = sc.image(a), sc.image(b)
    da, db = sc.depth(a), sc.depth(b)
    vis, uv, valid = visibility(sc.K, sc.c2w[a], sc.c2w[b], db, da)
    w = warp_colours(ia, uv, vis)
    err = np.abs(w.astype(float) - ib.astype(float)).mean(2)
    # panorama convention: back-project pano 0 with each candidate and compare with mesh depth
    V, F = sc.mesh()
    from scipy.spatial import cKDTree
    tree = cKDTree(V.cpu().numpy()[::3])
    poses = scanner_poses(sid)
    k0 = pano_ids(sid)[0]
    rgb, pd, az, el = read_pano(sid, k0)
    sel = (pd > 0)
    yy, xx = np.nonzero(sel)
    pick = np.random.default_rng(0).choice(len(yy), min(4000, len(yy)), replace=False)
    results = {}
    for conv in ("polar_z", "polar_-z", "elev_z"):
        d = pano_directions(az, el, conv)[yy[pick], xx[pick]] * pd[yy[pick], xx[pick], None]
        for pi, P in enumerate(poses):
            pts = d @ P[:3, :3].T + P[:3, 3]
            results[(conv, pi)] = float(np.median(tree.query(pts)[0]))
    best_conv = min(results, key=results.get)
    print(f"pano {k0} median distance to mesh (m) by convention and pose:",
          {f"{c}/{p}": round(v, 3) for (c, p), v in sorted(results.items(), key=lambda kv: kv[1])[:5]})
    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    for x in ax.ravel():
        x.axis("off")
    ax[0, 0].imshow(ia); ax[0, 0].set_title(f"input {sc.names[a]} (undistorted)")
    ax[0, 1].imshow(da, cmap="viridis"); ax[0, 1].set_title(f"mesh depth (holes {np.mean(da == 0):.1%})")
    ax[0, 2].imshow(ib); ax[0, 2].set_title(f"target {sc.names[b]}")
    ax[1, 0].imshow(w); ax[1, 0].set_title(f"input warped to target ({vis.mean():.0%} visible)")
    ax[1, 1].imshow(vis, cmap="gray"); ax[1, 1].set_title("visible / hidden")
    ax[1, 2].imshow(np.where(vis, err, np.nan), cmap="magma", vmin=0, vmax=80)
    ax[1, 2].set_title(f"|warped - target| on visible: mean {err[vis].mean():.1f} / 255")
    per_pano = {k: round(pano_mesh_distance(sid, k, tree) * 100, 1) for k in pano_ids(sid)}
    print("each panorama k with scanner pose k, median cm to mesh:", per_pano)
    fig.suptitle(f"ScanNet++ check {sid}: {len(sc.names)} photos ({sc.is_test.sum()} off-path); "
                 f"pano {k0} fits convention {best_conv[0]} with scanner pose {best_conv[1]} (median {results[best_conv]*100:.1f} cm to mesh)")
    fig.tight_layout()
    fig.savefig(out, dpi=85)
    print(out, "visible", round(float(vis.mean()), 3), "err", round(float(err[vis].mean()), 2))


if __name__ == "__main__":
    s = sys.argv[1]
    _check(s, Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"/tmp/scannetpp_check_{s}.png"))
