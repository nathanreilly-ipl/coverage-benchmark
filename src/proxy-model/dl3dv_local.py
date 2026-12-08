"""DL3DV from the copies already on the cluster: no S3 pull.

- frames: `DL3DV-10K_clean/<batch>/<hash>/video_4.mp4` (960x540; frame i is camera i);
- poses and intrinsics: `DL3DV-GS/<batch>/<hash>/cameras.json` (3DGS format: `rotation` is
  camera-to-world in OpenCV axes, `position` the camera centre, focal lengths at 3840x2160);
- depth: that scene's trained Gaussian splat (iteration 30000), as the *median depth* a splat
  renderer gives. Each Gaussian with opacity >= 0.02 is drawn as a disk of its projected size
  (largest axis, up to 4 px at half resolution). Each pixel's contributions are sorted by depth,
  and the depth taken is where accumulated opacity first reaches 0.5, so faint floaters in front
  of a surface don't win as they would in a nearest-centre z-buffer. Small holes are filled by a
  min filter. Coarse, but it is only used for visibility masks.

Check one scene (writes a verification sheet):
uv run --with av python src/proxy-model/dl3dv_local.py 1K/001dccbc1f78146a9f03861026613d8e73f39f372b545b26118e37a23c740d5f
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

CLEAN = Path("/mnt/data/scene4d/training_datasets_feedforward_video/DL3DV-10K_clean")
GS = Path("/mnt/data/scene4d/DL3DV-GS")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Scene:
    key: str                  # "<batch>/<hash>"
    frames: np.ndarray        # (n, H, W, 3) uint8
    c2w: np.ndarray           # (n, 4, 4) camera-to-world, OpenCV axes
    K: np.ndarray             # (3, 3) at the frames' resolution
    means: torch.Tensor       # (m, 3) Gaussian centres
    radius: torch.Tensor      # (m,) largest axis (world units)
    opacity: torch.Tensor     # (m,)

    @property
    def hw(self):
        return self.frames.shape[1:3]


def available(key: str) -> bool:
    return (CLEAN / key / "video_4.mp4").exists() and (GS / key / "point_cloud" / "iteration_30000" / "point_cloud.ply").exists()


def read_frames(path: Path) -> np.ndarray:
    import av  # uv run --with av
    with av.open(str(path)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def read_splat(path: Path, min_opacity: float = 0.02):
    """Centres and largest axis of the Gaussians whose opacity (after the sigmoid) is at least
    min_opacity."""
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        props = [l.split()[-1].decode() for l in header.splitlines() if l.startswith(b"property")]
        n = int(next(l for l in header.splitlines() if l.startswith(b"element vertex")).split()[-1])
        data = np.frombuffer(f.read(n * 4 * len(props)), dtype="<f4").reshape(n, len(props))
    xyz = data[:, [props.index(c) for c in "xyz"]]
    opacity = 1 / (1 + np.exp(-data[:, props.index("opacity")]))
    radius = np.exp(data[:, [props.index(f"scale_{k}") for k in range(3)]].max(1))
    keep = opacity >= min_opacity
    return (torch.as_tensor(xyz[keep].copy(), device=DEV),
            torch.as_tensor(radius[keep].copy(), device=DEV),
            torch.as_tensor(opacity[keep].copy(), device=DEV, dtype=torch.float32))


def load(key: str) -> Scene:
    frames = read_frames(CLEAN / key / "video_4.mp4")
    cams = sorted(json.loads((GS / key / "cameras.json").read_text()), key=lambda c: c["img_name"])
    if len(cams) != len(frames):
        raise ValueError(f"{key}: {len(frames)} frames but {len(cams)} cameras")
    H, W = frames.shape[1:3]
    s = W / cams[0]["width"]
    K = np.array([[cams[0]["fx"] * s, 0, W / 2], [0, cams[0]["fy"] * s, H / 2], [0, 0, 1]])
    c2w = np.tile(np.eye(4), (len(cams), 1, 1))
    for i, c in enumerate(cams):
        c2w[i, :3, :3] = np.array(c["rotation"])
        c2w[i, :3, 3] = np.array(c["position"])
    means, radius, opacity = read_splat(GS / key / "point_cloud" / "iteration_30000" / "point_cloud.ply")
    return Scene(key, frames, c2w, K, means, radius, opacity)


def depth_map(scene: Scene, i: int, scale: float = 0.5, fill: int = 2, max_r: int = 4) -> np.ndarray:
    """Depth (along the optical axis) at frame i, at the frames' resolution, from the splat:
    each Gaussian drawn as a disk of its projected largest axis (at most max_r px), z-buffered at
    `scale` x the resolution, holes filled by a (2*fill+1)^2 min filter of the valid pixels. 0
    where nothing projects."""
    H, W = scene.hw
    h, w = int(H * scale), int(W * scale)
    w2c = torch.as_tensor(np.linalg.inv(scene.c2w[i]), device=DEV, dtype=torch.float32)
    p = scene.means @ w2c[:3, :3].T + w2c[:3, 3]
    z = p[:, 2]
    K = torch.as_tensor(scene.K, device=DEV, dtype=torch.float32) * torch.tensor([[scale], [scale], [1.0]], device=DEV)
    uv = (p @ K.T)[:, :2] / z.clamp(min=1e-6)[:, None]
    u, v = uv[:, 0].floor().long(), uv[:, 1].floor().long()
    r = (K[0, 0] * scene.radius / z.clamp(min=1e-6)).round().clamp(0, max_r).long()
    front = z > 1e-3
    pix, zs, al = [], [], []
    for dy in range(-max_r, max_r + 1):
        for dx in range(-max_r, max_r + 1):
            rr = dx * dx + dy * dy
            uu, vv = u + dx, v + dy
            ok = front & (r * r >= rr) & (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            pix.append(vv[ok] * w + uu[ok]); zs.append(z[ok])
            # a Gaussian's opacity falls off away from its centre: weight the disk by exp(-d^2 / 2 r^2)
            al.append(scene.opacity[ok] * torch.exp(-rr / (2 * (r[ok].float() + 0.5) ** 2)))
    pix, zs, al = torch.cat(pix), torch.cat(zs), torch.cat(al).clamp(max=0.99)
    # sort by pixel, then depth; accumulate opacity front to back within each pixel
    order = torch.argsort(zs)
    pix, zs, al = pix[order], zs[order], al[order]
    order = torch.argsort(pix, stable=True)
    pix, zs, al = pix[order], zs[order], al[order]
    logT = torch.cumsum(torch.log1p(-al), 0)
    start = torch.ones_like(pix, dtype=torch.bool)
    start[1:] = pix[1:] != pix[:-1]
    seg = torch.cumsum(start.long(), 0) - 1
    first = torch.nonzero(start).squeeze(1)
    before = torch.zeros(len(first), device=DEV)
    before[1:] = logT[first[1:] - 1]
    acc = 1 - torch.exp(logT - before[seg])          # opacity accumulated up to and including each entry
    hit = acc >= 0.5
    d = torch.full((h * w,), float("inf"), device=DEV)
    d.scatter_reduce_(0, pix[hit], zs[hit], reduce="amin")   # first depth reaching 0.5
    d = d.view(1, 1, h, w)
    filled = -torch.nn.functional.max_pool2d(-d, 2 * fill + 1, stride=1, padding=fill)
    d = torch.where(torch.isinf(d), filled, d)
    d = torch.nn.functional.interpolate(torch.where(torch.isinf(d), torch.zeros_like(d), d), size=(H, W), mode="nearest")
    return d[0, 0].cpu().numpy()


def warp(scene: Scene, src: int, dst: int, depth_dst: np.ndarray, depth_src: np.ndarray, tol: float = 0.05):
    """Frame src's colours seen from camera dst, and the mask of dst pixels visible from src: dst
    pixels back-projected with depth_dst, projected into src, inside its image, and within tol of
    depth_src there (not occluded)."""
    H, W = scene.hw
    vv, uu = np.mgrid[0:H, 0:W]
    z = depth_dst
    rays = np.linalg.inv(scene.K) @ np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(H * W)])
    pts = (scene.c2w[dst][:3, :3] @ (rays * z.ravel()) + scene.c2w[dst][:3, 3:4])
    w2c = np.linalg.inv(scene.c2w[src])
    q = w2c[:3, :3] @ pts + w2c[:3, 3:4]
    uv = (scene.K @ q)[:2] / np.maximum(q[2], 1e-6)
    us, vs = np.floor(uv[0]).astype(int), np.floor(uv[1]).astype(int)
    inside = (z.ravel() > 0) & (q[2] > 1e-3) & (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
    visible = np.zeros(H * W, bool)
    idx = np.flatnonzero(inside)
    ds = depth_src[vs[idx], us[idx]]
    visible[idx] = (ds > 0) & (np.abs(q[2, idx] - ds) < tol * ds)
    out = np.zeros((H * W, 3), np.uint8)
    out[visible] = scene.frames[src][vs[visible], us[visible]]
    return out.reshape(H, W, 3), visible.reshape(H, W)


def _check(key: str, out: Path):
    import matplotlib.pyplot as plt
    sc = load(key)
    n = len(sc.frames)
    a, b = n // 3, n // 3 + 15
    da, db = depth_map(sc, a), depth_map(sc, b)
    warped, vis = warp(sc, a, b, db, da)
    err = np.abs(warped.astype(float) - sc.frames[b].astype(float)).mean(2)
    fig, ax = plt.subplots(2, 3, figsize=(15, 6))
    for x in ax.ravel():
        x.axis("off")
    ax[0, 0].imshow(sc.frames[a]); ax[0, 0].set_title(f"input frame {a}")
    ax[0, 1].imshow(da, cmap="viridis"); ax[0, 1].set_title(f"splat depth {a} (holes: {np.mean(da == 0):.1%})")
    ax[0, 2].imshow(sc.frames[b]); ax[0, 2].set_title(f"target frame {b}")
    ax[1, 0].imshow(warped); ax[1, 0].set_title(f"input warped to target ({vis.mean():.0%} visible)")
    ax[1, 1].imshow(vis, cmap="gray"); ax[1, 1].set_title("visible (white) / hidden (black)")
    ax[1, 2].imshow(np.where(vis, err, np.nan), cmap="magma", vmin=0, vmax=80)
    ax[1, 2].set_title(f"|warped - target| on visible: mean {err[vis].mean():.1f} / 255")
    fig.suptitle(f"DL3DV local check: {key}  ({n} frames, {sc.hw[1]}x{sc.hw[0]}, {len(sc.means):,} Gaussians, median depth)")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    print(out, "visible", round(float(vis.mean()), 3), "mean abs err", round(float(err[vis].mean()), 2))


if __name__ == "__main__":
    k = sys.argv[1]
    _check(k, Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"/tmp/dl3dv_check_{k.split('/')[-1][:12]}.png"))
