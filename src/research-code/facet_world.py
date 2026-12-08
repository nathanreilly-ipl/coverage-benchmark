"""A toy world for testing ways of predicting a view-synthesis model's coverage.

Research code, not part of the package. See docs/research/proxy-ground-truth.md.

A *scene* is a ring of K=8 wall slots seen from the middle of a room. Each slot shows one object.
Three facets decide a scene:

- room type: a template sequence of objects, placed at a random rotation, with some slots
  swapped for random objects;
- style: a colour transform, plus a floor pattern (retro has a checkered floor);
- lighting: a global gain and tint.

A *view* is three neighbouring slots: an 8 x 24 RGB image, 576 numbers. The task, like
camera-controlled novel view synthesis, is to predict the view `delta` slots further round
from one input view and the offset. At delta=1 two of the three target slots are visible in
the input, so it is mostly reprojection. At delta=3 or 4 nothing of the target is visible,
so it has to be hallucinated from what the model has learned about rooms of that kind.

A *restaurant* in *retro* style is the toy's 1950s diner. Restaurants share table, chair,
window and door with living rooms and the counter with kitchens; retro floors appear in every
room type.

The proxy is an MLP trained with MSE, so it predicts the posterior mean. A diffusion model
would sample instead, but its denoising loss is the same kind of quantity.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

ROOMS = ["bedroom", "bathroom", "kitchen", "living", "restaurant"]
STYLES = ["modern", "rustic", "retro"]
LIGHTS = ["day", "warm", "dim"]
CELLS = list(itertools.product(range(len(ROOMS)), range(len(STYLES)), range(len(LIGHTS))))

TEMPLATES = {
    "bedroom": ["bed", "nightstand", "lamp", "window", "wardrobe", "desk", "chair", "door"],
    "bathroom": ["toilet", "sink", "mirror", "window", "bathtub", "cabinet", "plant", "door"],
    "kitchen": ["stove", "counter", "sink", "window", "fridge", "cabinet", "table", "door"],
    "living": ["sofa", "lamp", "tv", "window", "shelf", "table", "chair", "door"],
    "restaurant": ["booth", "table", "counter", "sign", "stool", "window", "chair", "door"],
}
OBJECTS = sorted({o for t in TEMPLATES.values() for o in t})
K = 8            # slots round a room
H, W = 8, 8      # pixels per slot
VIEW = 3         # slots per view
DELTAS = (1, 2, 3, 4)
D_VIEW = H * W * VIEW * 3
SWAP = 0.15      # chance a slot holds a random object instead of the template's


def _smooth_field(rng, h, w, c, scale=3):
    """A smooth random image: low-resolution noise upsampled."""
    lo = rng.normal(size=(scale, scale, c))
    ys = np.linspace(0, scale - 1, h)
    xs = np.linspace(0, scale - 1, w)
    y0 = np.floor(ys).astype(int).clip(0, scale - 2)
    x0 = np.floor(xs).astype(int).clip(0, scale - 2)
    fy = (ys - y0)[:, None, None]
    fx = (xs - x0)[None, :, None]
    a = lo[y0][:, x0]
    b = lo[y0][:, x0 + 1]
    cc = lo[y0 + 1][:, x0]
    d = lo[y0 + 1][:, x0 + 1]
    return (a * (1 - fy) * (1 - fx) + b * (1 - fy) * fx + cc * fy * (1 - fx) + d * fy * fx)


@dataclass
class Appearance:
    """Fixed appearance tables: object patterns, style transforms, floors, lights."""
    obj: np.ndarray        # (n_obj, H, W, 3), each object's pattern, floor rows left out
    style_mix: np.ndarray  # (n_style, 3, 3) colour transform
    floor: np.ndarray      # (n_style, 2, W, 3) floor pattern under each slot
    gain: np.ndarray       # (n_light,)
    tint: np.ndarray       # (n_light, 3)


def make_appearance(seed: int = 0) -> Appearance:
    rng = np.random.default_rng(seed)
    obj = np.empty((len(OBJECTS), H, W, 3))
    for i in range(len(OBJECTS)):
        base = rng.uniform(0.2, 0.8, size=3)
        field = 0.25 * _smooth_field(rng, H, W, 3)
        mask = (_smooth_field(rng, H, W, 1, scale=2) > -0.2).astype(float)   # object silhouette
        wall = np.full((H, W, 3), 0.55)
        obj[i] = mask * (base + field) + (1 - mask) * wall
    style_mix = np.stack([
        np.eye(3),                                                    # modern: as is
        np.array([[0.9, 0.2, 0.0], [0.1, 0.8, 0.1], [0.0, 0.1, 0.6]]),  # rustic: warm, brown
        np.array([[0.6, 0.0, 0.5], [0.3, 0.9, 0.0], [0.0, 0.5, 0.7]]),  # retro: pastel shift
    ])
    floor = np.zeros((len(STYLES), 2, W, 3))
    floor[0] = 0.5                                                    # modern: plain grey
    floor[1] = (0.35 + 0.1 * np.sin(np.arange(W) * 1.3))[None, :, None] * np.array([1.0, 0.7, 0.4])
    checker = (np.indices((2, W)).sum(0) % 2).astype(float)          # retro: checkered
    floor[2] = (0.1 + 0.8 * checker)[..., None]
    gain = np.array([1.0, 0.85, 0.45])
    tint = np.array([[1.0, 1.0, 1.0], [1.1, 0.95, 0.75], [0.8, 0.9, 1.15]])
    return Appearance(obj, style_mix, floor, gain, tint)


@dataclass
class Scenes:
    """A batch of scenes: facets and the object in each slot."""
    room: np.ndarray       # (n,)
    style: np.ndarray      # (n,)
    light: np.ndarray      # (n,)
    slots: np.ndarray      # (n, K) object indices
    jitter: np.ndarray     # (n, K, 3) per-slot colour jitter

    def __len__(self):
        return len(self.room)

    def subset(self, idx):
        return Scenes(self.room[idx], self.style[idx], self.light[idx], self.slots[idx], self.jitter[idx])

    def cell(self):
        """Index into CELLS."""
        return (self.room * len(STYLES) + self.style) * len(LIGHTS) + self.light


def sample_scenes(rng, n: int, cell_weights: np.ndarray | None = None) -> Scenes:
    """n scenes; cell_weights (len(CELLS),) is the mix of facet cells, uniform when None."""
    w = np.ones(len(CELLS)) if cell_weights is None else np.asarray(cell_weights, float)
    w = w / w.sum()
    cells = rng.choice(len(CELLS), size=n, p=w)
    room = np.array([CELLS[c][0] for c in cells])
    style = np.array([CELLS[c][1] for c in cells])
    light = np.array([CELLS[c][2] for c in cells])
    tmpl = np.array([[OBJECTS.index(o) for o in TEMPLATES[r]] for r in ROOMS])
    rot = rng.integers(0, K, size=n)
    slots = tmpl[room][np.arange(n)[:, None], (np.arange(K)[None, :] + rot[:, None]) % K]
    swap = rng.random((n, K)) < SWAP
    slots = np.where(swap, rng.integers(0, len(OBJECTS), size=(n, K)), slots)
    jitter = rng.normal(scale=0.04, size=(n, K, 3))
    return Scenes(room, style, light, slots, jitter)


def render_slots(app: Appearance, s: Scenes) -> np.ndarray:
    """Every slot of every scene: (n, K, H, W, 3), floor in the bottom two rows."""
    img = app.obj[s.slots] + s.jitter[:, :, None, None, :]                    # (n, K, H, W, 3)
    img[:, :, H - 2:] = app.floor[s.style][:, None]
    img = np.einsum("nkhwc,ndc->nkhwd", img, app.style_mix[s.style])
    img = img * (app.gain[s.light][:, None, None, None, None] * app.tint[s.light][:, None, None, None, :])
    return img.clip(0, 1).astype(np.float32)


def view(slot_imgs: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """The view at slot `cam` (per scene): slots cam..cam+2, flattened to (n, D_VIEW)."""
    n = len(slot_imgs)
    idx = (cam[:, None] + np.arange(VIEW)[None, :]) % K
    v = slot_imgs[np.arange(n)[:, None], idx]                                 # (n, VIEW, H, W, 3)
    return v.transpose(0, 2, 1, 3, 4).reshape(n, -1)


def pairs(app: Appearance, s: Scenes, rng, cams_per_scene: int = K, deltas=DELTAS):
    """Training pairs: (input view, offset one-hot, target view), every camera and offset."""
    imgs = render_slots(app, s)
    n = len(s)
    if cams_per_scene >= K:
        cams = np.tile(np.arange(K), (n, 1))
    else:
        cams = np.stack([rng.choice(K, cams_per_scene, replace=False) for _ in range(n)])
    xs, ds, ys = [], [], []
    for j in range(cams.shape[1]):
        c = cams[:, j]
        x = view(imgs, c)
        for d in deltas:
            xs.append(x)
            ys.append(view(imgs, c + d))
            ds.append(np.full(n, DELTAS.index(d)))
    return np.concatenate(xs), np.concatenate(ds), np.concatenate(ys)


def items(app: Appearance, s: Scenes, rng):
    """Reference items: one input view per scene (a random camera), with every offset's target.
    Returns x (n, D), y (n, len(DELTAS), D), cam (n,)."""
    imgs = render_slots(app, s)
    cam = rng.integers(0, K, size=len(s))
    x = view(imgs, cam)
    y = np.stack([view(imgs, cam + d) for d in DELTAS], axis=1)
    return x, y, cam


# ---------------------------------------------------------------- proxy model

class Proxy(nn.Module):
    def __init__(self, width: int = 1024, depth: int = 2):
        super().__init__()
        layers, d_in = [], D_VIEW + len(DELTAS)
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.GELU()]
            d_in = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, D_VIEW)

    def features(self, x, d):
        """d = -1 hides the offset (pretraining on videos without camera labels)."""
        oh = torch.nn.functional.one_hot(d.clamp(min=0), len(DELTAS)).float() * (d >= 0).float()[:, None]
        return self.body(torch.cat([x, oh], dim=1))

    def forward(self, x, d):
        return self.head(self.features(x, d))


DEV = "cuda" if torch.cuda.is_available() else "cpu"


def train(model: nn.Module, data, steps: int, seed: int, lr: float = 1e-3, batch: int = 512,
          hide_delta: bool = False, checkpoints=()):
    """Train on (x, d, y) arrays with Adam and a cosine schedule. hide_delta zeroes the offset
    input (pretraining on videos without camera labels). Returns state dicts at `checkpoints`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x, d, y = (torch.as_tensor(a, device=DEV) for a in data)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    saved = {}
    model.train()
    for step in range(steps):
        if step in checkpoints:
            saved[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        i = torch.randint(0, len(x), (batch,), generator=g).to(DEV)
        xi, di = x[i], d[i]
        pred = model(xi, torch.full_like(di, -1) if hide_delta else di)
        loss = ((pred - y[i]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return saved


@torch.no_grad()
def item_errors(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per item and offset MSE: (n, len(DELTAS))."""
    xt = torch.as_tensor(x, device=DEV)
    out = []
    for j in range(len(DELTAS)):
        d = torch.full((len(x),), j, device=DEV, dtype=torch.long)
        pred = model(xt, d)
        out.append(((pred - torch.as_tensor(y[:, j], device=DEV)) ** 2).mean(1))
    return torch.stack(out, 1).cpu().numpy()


class PatchProxy(nn.Module):
    """A small transformer over 4 x 4 patches, closer to a DiT's inductive bias than the MLP:
    12 input patch tokens and 12 query tokens (output position + offset) attend jointly, so
    content can be routed from input to output position instead of relearned per position."""

    P = 4

    def __init__(self, dim: int = 128, depth: int = 4, heads: int = 4):
        super().__init__()
        self.n = (H // self.P) * (VIEW * W // self.P)
        pd = self.P * self.P * 3
        self.inp = nn.Linear(pd, dim)
        self.pos_in = nn.Parameter(torch.randn(self.n, dim) * 0.02)
        self.pos_out = nn.Parameter(torch.randn(self.n, dim) * 0.02)
        self.delta = nn.Embedding(len(DELTAS) + 1, dim)          # last row: hidden offset
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, pd)

    def _patch(self, x):
        n, P = len(x), self.P
        x = x.view(n, H // P, P, VIEW * W // P, P, 3).permute(0, 1, 3, 2, 4, 5)
        return x.reshape(n, self.n, P * P * 3)

    def _unpatch(self, t):
        n, P = len(t), self.P
        t = t.view(n, H // P, VIEW * W // P, P, P, 3).permute(0, 1, 3, 2, 4, 5)
        return t.reshape(n, -1)

    def _run(self, x, d):
        d = torch.where(d < 0, torch.full_like(d, len(DELTAS)), d)
        src = self.inp(self._patch(x)) + self.pos_in
        q = (self.pos_out + self.delta(d)[:, None, :]).expand(len(x), -1, -1)
        h = self.tf(torch.cat([src, q], 1))[:, self.n:]
        return self.norm(h)

    def features(self, x, d):
        return self._run(x, d).mean(1)

    def forward(self, x, d):
        return self._unpatch(self.out(self._run(x, d)))


def new_proxy(seed: int, width: int = 1024, depth: int = 2, kind: str = "mlp") -> nn.Module:
    torch.manual_seed(seed)
    if kind == "patch":
        return PatchProxy(width, depth).to(DEV)
    return Proxy(width, depth).to(DEV)


def fit_and_score(app, train_scenes: Scenes, ref_x, ref_y, seed: int, steps: int = 3000,
                  width: int = 1024, depth: int = 2, init: dict | None = None, lr: float = 1e-3,
                  kind: str = "mlp"):
    """Train a fresh proxy (or one from `init`) on train_scenes, return per-item errors."""
    rng = np.random.default_rng(seed)
    data = pairs(app, train_scenes, rng)
    model = new_proxy(seed, width, depth, kind)
    if init is not None:
        model.load_state_dict(init)
    train(model, data, steps, seed, lr=lr)
    return item_errors(model, ref_x, ref_y), model


# ---------------------------------------------------------------- coverage predictors

def l2n(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)


def knn_margin(ref: np.ndarray, syn: np.ndarray, k: int = 5) -> np.ndarray:
    """The benchmark's per-photo margin: distance to the nearest synthetic row over the k-th
    nearest other reference row, cosine distance on unit vectors. Below 1 is covered."""
    from coverage_benchmark.metrics.knn import kth_neighbour_distance
    ref, syn = l2n(ref), l2n(syn)
    cos = lambda A, B: 1.0 - A @ B.T
    radius = kth_neighbour_distance(ref, cos, k)
    nn = np.empty(len(ref))
    for s in range(0, len(ref), 2048):
        nn[s:s + 2048] = cos(ref[s:s + 2048], syn).min(1)
    return nn / radius


def facet_counts(train: Scenes, ref: Scenes) -> dict[str, np.ndarray]:
    """Per reference scene, how its facets are represented in the training scenes:
    the room type alone (a category tree's unit), each facet alone, each pair, the full cell."""
    def count(keys_train, keys_ref):
        u, c = np.unique(keys_train, return_counts=True)
        table = dict(zip(u.tolist(), c.tolist()))
        return np.array([table.get(k, 0) for k in keys_ref.tolist()], float)

    tr = np.stack([train.room, train.style, train.light], 1)
    rf = np.stack([ref.room, ref.style, ref.light], 1)
    one = [count(tr[:, a], rf[:, a]) for a in range(3)]
    two = [count(tr[:, a] * 10 + tr[:, b], rf[:, a] * 10 + rf[:, b]) for a, b in [(0, 1), (0, 2), (1, 2)]]
    full = count(train.cell(), ref.cell())
    return {
        "room": one[0],
        "min_single": np.min(one, 0),
        "min_pair": np.min(two, 0),
        "cell": full,
    }
