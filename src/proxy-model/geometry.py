"""Shared geometry for building reference episodes: mesh depth, visibility, orbit selection.

Conventions: cameras are pinhole, OpenCV axes (x right, y down, z forward); `c2w` is a 4x4
camera-to-world matrix; `K` is 3x3 at the image's resolution; depth is distance along the
optical axis, 0 where unknown.
"""

from __future__ import annotations

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ mesh depth

def rasterize_depth(verts: torch.Tensor, faces: torch.Tensor, c2w: np.ndarray, K: np.ndarray,
                    hw: tuple[int, int], tile: int = 8, near: float = 0.05, chunk: int = 300_000) -> np.ndarray:
    """Depth of a triangle mesh seen from one camera, at resolution hw (K must be at hw).

    Triangles are projected; each one's pixels inside a tile x tile box from its bounding box's
    corner are tested by barycentric coordinates, and depth is interpolated perspective-correctly
    (1/z linear in screen space). Triangles whose box is larger than the tile are split into four
    until it fits (up to 4 times); triangles crossing the near plane are dropped."""
    H, W = hw
    w2c = torch.as_tensor(np.linalg.inv(c2w), device=DEV, dtype=torch.float32)
    Kt = torch.as_tensor(K, device=DEV, dtype=torch.float32)
    v = verts @ w2c[:3, :3].T + w2c[:3, 3]
    tri = v[faces]                                              # (M, 3, 3) camera coords
    keep = (tri[..., 2] > near).all(1)
    tri = tri[keep]
    uvz = torch.cat([(tri @ Kt.T)[..., :2] / tri[..., 2:3], tri[..., 2:3]], -1)   # (M, 3, 3): u, v, z
    lo, hi = uvz[..., :2].amin(1), uvz[..., :2].amax(1)
    on = (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H)
    uvz = uvz[on]
    # split large triangles at edge midpoints; z interpolated in 1/z for the midpoints' depth
    for _ in range(4):
        ext = (uvz[..., :2].amax(1) - uvz[..., :2].amin(1)).amax(1)
        big = ext > tile - 1
        if not big.any():
            break
        t = uvz[big]
        def mid(a, b):
            iz = 0.5 * (1 / a[:, 2] + 1 / b[:, 2])
            m = 0.5 * (a + b)
            m[:, 2] = 1 / iz
            return m
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        sub = torch.stack([torch.stack([a, ab, ca], 1), torch.stack([ab, b, bc], 1),
                           torch.stack([ca, bc, c], 1), torch.stack([ab, bc, ca], 1)], 0).reshape(-1, 3, 3)
        uvz = torch.cat([uvz[~big], sub])
    depth = torch.full((H * W,), float("inf"), device=DEV)
    oy, ox = torch.meshgrid(torch.arange(tile, device=DEV), torch.arange(tile, device=DEV), indexing="ij")
    off = torch.stack([ox.ravel(), oy.ravel()], 1).float()      # (T, 2)
    for s in range(0, len(uvz), chunk):
        t = uvz[s:s + chunk]
        base = t[..., :2].amin(1).floor()                       # (m, 2)
        px = base[:, None, :] + off[None]                       # (m, T, 2) pixel corners
        p = px + 0.5                                            # pixel centres
        a, b, c = t[:, 0, :2], t[:, 1, :2], t[:, 2, :2]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok_den = den.abs() > 1e-9
        den = torch.where(ok_den, den, torch.ones_like(den))
        w0 = ((b[:, None, 1] - c[:, None, 1]) * (p[..., 0] - c[:, None, 0]) + (c[:, None, 0] - b[:, None, 0]) * (p[..., 1] - c[:, None, 1])) / den[:, None]
        w1 = ((c[:, None, 1] - a[:, None, 1]) * (p[..., 0] - c[:, None, 0]) + (a[:, None, 0] - c[:, None, 0]) * (p[..., 1] - c[:, None, 1])) / den[:, None]
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & ok_den[:, None]
        iz = w0 / t[:, None, 0, 2] + w1 / t[:, None, 1, 2] + w2 / t[:, None, 2, 2]
        z = 1 / iz.clamp(min=1e-9)
        u, vv = px[..., 0].long(), px[..., 1].long()
        inside &= (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
        depth.scatter_reduce_(0, (vv * W + u)[inside], z[inside], reduce="amin")
    depth[torch.isinf(depth)] = 0
    return depth.view(H, W).cpu().numpy()


# ------------------------------------------------------------------ visibility

def visibility(K: np.ndarray, c2w_src: np.ndarray, c2w_dst: np.ndarray, depth_dst: np.ndarray,
               depth_src: np.ndarray, tol: float = 0.05):
    """Which pixels of camera dst are visible from camera src (both pinhole, same K and size):
    back-projected with depth_dst, projected into src, inside its image and within tol (relative)
    of depth_src there. Returns (visible mask, src pixel coordinates (H, W, 2), valid mask), where
    valid marks pixels with known depth."""
    H, W = depth_dst.shape
    vv, uu = np.mgrid[0:H, 0:W]
    rays = np.linalg.inv(K) @ np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(H * W)])
    z = depth_dst.ravel()
    pts = c2w_dst[:3, :3] @ (rays * z) + c2w_dst[:3, 3:4]
    w2c = np.linalg.inv(c2w_src)
    q = w2c[:3, :3] @ pts + w2c[:3, 3:4]
    uv = (K @ q)[:2] / np.maximum(q[2], 1e-6)
    us, vs = np.floor(uv[0]).astype(int), np.floor(uv[1]).astype(int)
    valid = z > 0
    inside = valid & (q[2] > 1e-3) & (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
    vis = np.zeros(H * W, bool)
    idx = np.flatnonzero(inside)
    ds = depth_src[vs[idx], us[idx]]
    vis[idx] = (ds > 0) & (np.abs(q[2, idx] - ds) < tol * ds)
    return vis.reshape(H, W), np.stack([uv[0], uv[1]], -1).reshape(H, W, 2), valid.reshape(H, W)


def warp_colours(img_src: np.ndarray, src_uv: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """Source colours at the given source pixel coordinates (nearest), black where not visible."""
    H, W = vis.shape
    out = np.zeros((H, W, 3), np.uint8)
    u = np.clip(src_uv[..., 0].astype(int), 0, img_src.shape[1] - 1)
    v = np.clip(src_uv[..., 1].astype(int), 0, img_src.shape[0] - 1)
    out[vis] = img_src[v[vis], u[vis]]
    return out


def reprojection_error(img_src, img_dst, K, c2w_src, c2w_dst, depth_src, depth_dst):
    """Mean absolute colour difference (0-255) between dst and src warped into dst, over pixels
    visible from src; and the visible share. The depth check for a scene."""
    vis, uv, _ = visibility(K, c2w_src, c2w_dst, depth_dst, depth_src)
    if vis.sum() < 100:
        return float("nan"), float(vis.mean())
    w = warp_colours(img_src, uv, vis)
    err = np.abs(w.astype(float) - img_dst.astype(float)).mean(2)
    return float(err[vis].mean()), float(vis.mean())


# ------------------------------------------------------------------ orbits

def up_vector(c2w: np.ndarray, world_up: np.ndarray | None = None) -> np.ndarray:
    """World up: given, or the mean of the cameras' up axes (-y in OpenCV), normalised."""
    if world_up is not None:
        return world_up / np.linalg.norm(world_up)
    u = -c2w[:, :3, 1].mean(0)
    return u / np.linalg.norm(u)


def orbit(c2w: np.ndarray, K: np.ndarray, hw, i: int, subject: np.ndarray, up: np.ndarray,
          depth_at=None, centre_frac: float = 0.3, dist_range=(0.6, 1.6), step_deg: float = 20.0,
          tol_deg: float = 7.0):
    """Targets for an orbit episode from input camera i around a subject point.

    A camera qualifies when the subject projects within centre_frac of the image half-size from
    the centre, its distance to the subject is within dist_range x the input's, and (if depth_at
    is given: depth_at(j, u, v) -> depth) the subject is not occluded there. Qualifying cameras
    get an azimuth around the up axis through the subject (0 = the input, positive
    counter-clockwise seen from above). One camera per step_deg slot, nearest the slot centre
    within tol_deg, is kept. Returns [(camera index, azimuth deg)] sorted by azimuth."""
    H, W = hw
    C = c2w[:, :3, 3]
    d_in = np.linalg.norm(C[i] - subject)
    def flat(v):
        v = v - (v @ up) * up
        return v / max(np.linalg.norm(v), 1e-9)
    ref = flat(C[i] - subject)
    side = np.cross(up, ref)
    cand = []
    for j in range(len(c2w)):
        if j == i:
            continue
        dist = np.linalg.norm(C[j] - subject)
        if not (dist_range[0] * d_in <= dist <= dist_range[1] * d_in):
            continue
        w2c = np.linalg.inv(c2w[j])
        q = w2c[:3, :3] @ subject + w2c[:3, 3]
        if q[2] <= 0.05:
            continue
        u, v = (K @ q)[:2] / q[2]
        if abs(u - W / 2) > centre_frac * W / 2 or abs(v - H / 2) > centre_frac * H / 2:
            continue
        if depth_at is not None:
            d = depth_at(j, u, v)
            if d > 0 and q[2] > d * 1.1:
                continue
        f = flat(C[j] - subject)
        az = np.degrees(np.arctan2(f @ side, f @ ref))
        cand.append((j, az))
    slots = {}
    for j, az in cand:
        k = int(np.round(az / step_deg))
        off = abs(az - k * step_deg)
        if off <= tol_deg and (k not in slots or off < slots[k][1]):
            slots[k] = (j, off, az)
    return sorted([(j, az) for j, _, az in slots.values()], key=lambda t: t[1])
