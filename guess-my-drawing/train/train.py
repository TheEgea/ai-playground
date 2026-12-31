"""Train the "Guess My Drawing" CNN on Google's Quick, Draw! dataset (CC BY 4.0).

    python train.py download   # fetch the first chunk of each class into data/raw
    python train.py prepare    # parse strokes into data/*.npy
    python train.py train      # train (CUDA if available) -> out/model.pt
    python train.py export     # int8 weights + samples + reference outputs -> out/

Needs torch and numpy. data/ and out/ are relative to --root (default: cwd).
"""
import argparse, base64, json, math, random, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = [
    "cat", "dog", "house", "bicycle", "car", "tree", "flower", "sun", "moon", "star",
    "cloud", "rainbow", "lightning", "umbrella", "fish", "bird", "butterfly", "snail", "spider", "elephant",
    "rabbit", "apple", "banana", "pizza", "ice cream", "donut", "mushroom", "cactus", "airplane", "sailboat",
    "clock", "eye", "face", "hand", "key", "chair", "table", "cup", "guitar", "crown",
    "envelope", "scissors", "eyeglasses", "light bulb", "ladder", "hat", "book", "pants", "t-shirt", "snowman",
]
URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson"

# Shared with the browser (src/net.js): keep both sides identical.
SIZE, PAD, RADIUS = 48, 4, 1.0
MAXP = 160
N_TRAIN, N_VAL, N_TEST = 12000, 500, 500
CHUNK = 14_000_000  # bytes per class, enough for 13k recognised drawings


# ---------------------------------------------------------------- data
def download(root):
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    def get(name):
        dst = raw / f"{name}.ndjson"
        if dst.exists():
            return
        req = urllib.request.Request(URL.format(urllib.parse.quote(name)),
                                     headers={"Range": f"bytes=0-{CHUNK - 1}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            body = r.read()
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(body[: body.rfind(b"\n") + 1])
        tmp.replace(dst)
        print(name, len(body), flush=True)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, CLASSES))


def pack(drawing):
    """Strokes -> (points[MAXP,2] uint8, stroke_id[MAXP] uint8; 0 = padding)."""
    strokes = []
    for xs, ys in drawing:
        s = list(zip(xs, ys))
        if len(s) == 1:
            s = s * 2  # a dot is a zero-length segment
        strokes.append(s)
    total = sum(len(s) for s in strokes)
    if total > MAXP:  # thin long drawings, keeping stroke ends
        keep = MAXP / total
        thinned, used = [], 0
        for s in strokes:
            n = max(2, int(len(s) * keep))
            idx = np.linspace(0, len(s) - 1, n).round().astype(int)
            if used + n > MAXP:
                break
            thinned.append([s[i] for i in idx])
            used += n
        strokes = thinned
    pts = np.zeros((MAXP, 2), np.uint8)
    sid = np.zeros(MAXP, np.uint8)
    i = 0
    for k, s in enumerate(strokes):
        pts[i:i + len(s)] = s
        sid[i:i + len(s)] = min(k + 1, 255)
        i += len(s)
    return pts, sid


def prepare(root):
    splits = {"train": N_TRAIN, "val": N_VAL, "test": N_TEST}
    out = {s: ([], [], []) for s in splits}
    for c, name in enumerate(CLASSES):
        rows = []
        with open(root / "data" / "raw" / f"{name}.ndjson", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["recognized"]:
                    rows.append(d["drawing"])
                if len(rows) == sum(splits.values()):
                    break
        if len(rows) < N_VAL + N_TEST + 8000:
            raise SystemExit(f"{name}: only {len(rows)} drawings")
        random.Random(c).shuffle(rows)
        cut = {"test": rows[:N_TEST], "val": rows[N_TEST:N_TEST + N_VAL], "train": rows[N_TEST + N_VAL:]}
        for s, part in cut.items():
            for d in part:
                p, i = pack(d)
                out[s][0].append(p)
                out[s][1].append(i)
                out[s][2].append(c)
        print(name, len(rows), flush=True)
    for s, (p, i, y) in out.items():
        np.savez(root / "data" / f"{s}.npz", p=np.stack(p), s=np.stack(i), y=np.array(y, np.int64))
        print(s, len(y))


# ---------------------------------------------------------------- rasteriser
def rasterize(p, s, radius, shift=None, chunk=64):
    """p: (B,N,2) float, s: (B,N) stroke ids -> (B,1,SIZE,SIZE) in [0,1].

    The bounding box is fitted to the canvas (aspect kept), then each pixel gets
    clamp(radius + .5 - distance_to_nearest_segment, 0, 1).
    """
    if len(p) > chunk:  # keeps GPU memory low
        return torch.cat([rasterize(p[i:i + chunk], s[i:i + chunk],
                                    radius[i:i + chunk] if torch.is_tensor(radius) else radius,
                                    None if shift is None else shift[i:i + chunk], chunk)
                          for i in range(0, len(p), chunk)])
    valid = (s > 0)[..., None]
    lo = torch.where(valid, p, torch.full_like(p, 1e9)).amin(1)
    hi = torch.where(valid, p, torch.full_like(p, -1e9)).amax(1)
    side = (hi - lo).amax(1).clamp(min=1.0)
    scale = (SIZE - 2 * PAD) / side
    p = (p - ((lo + hi) / 2)[:, None]) * scale[:, None, None] + SIZE / 2
    if shift is not None:
        p = p + shift[:, None]
    a, b = p[:, :-1], p[:, 1:]
    seg = (s[:, :-1] > 0) & (s[:, :-1] == s[:, 1:])
    width = int(seg.sum(1).max())
    order = torch.argsort((~seg).to(torch.int8), dim=1, stable=True)[:, :width]
    a = torch.gather(a, 1, order[..., None].expand(-1, -1, 2))
    b = torch.gather(b, 1, order[..., None].expand(-1, -1, 2))
    seg = torch.gather(seg, 1, order)
    g = torch.arange(SIZE, device=p.device, dtype=p.dtype) + 0.5
    gx, gy = g.repeat(SIZE), g.repeat_interleave(SIZE)
    dx, dy = (b - a).unbind(-1)
    l2 = (dx * dx + dy * dy).clamp(min=1e-12)
    px = gx[None, :, None] - a[:, None, :, 0]
    py = gy[None, :, None] - a[:, None, :, 1]
    t = ((px * dx[:, None] + py * dy[:, None]) / l2[:, None]).clamp(0, 1)
    d = ((px - t * dx[:, None]) ** 2 + (py - t * dy[:, None]) ** 2)
    d = d.masked_fill(~seg[:, None], 1e9).amin(2).sqrt()
    r = radius[:, None] if torch.is_tensor(radius) else radius
    return (r + 0.5 - d).clamp(0, 1).view(-1, 1, SIZE, SIZE)


def augment(p, s):
    B, dev = p.shape[0], p.device
    # Partial drawings, so the net can guess while the visitor is still drawing.
    n = (s > 0).sum(1)
    frac = torch.where(torch.rand(B, device=dev) < 0.45, torch.rand(B, device=dev) * 0.8 + 0.2, 1.0)
    keep = (n * frac).long().clamp(min=6)
    s = torch.where(torch.arange(MAXP, device=dev)[None] < keep[:, None], s, 0)
    ang = (torch.rand(B, device=dev) - 0.5) * math.radians(30)
    c, sn = ang.cos(), ang.sin()
    sx, sy = (torch.rand(2, B, device=dev) * 0.3 + 0.85)
    shear = (torch.rand(B, device=dev) - 0.5) * 0.3
    m = torch.stack([c * sx, -sn * sy + shear, sn * sx, c * sy], 1).view(B, 2, 2)
    p = torch.bmm(p, m.transpose(1, 2)) + torch.randn_like(p) * 1.5
    flip = torch.rand(B, device=dev) < 0.5
    p = torch.cat([torch.where(flip[:, None], -p[..., 0], p[..., 0])[..., None], p[..., 1:]], -1)
    radius = torch.rand(B, device=dev) * 0.7 + 0.7
    shift = (torch.rand(B, 2, device=dev) - 0.5) * 3
    return p, s, radius, shift


# ---------------------------------------------------------------- model
CHANNELS = [(32,), (48, 48), (80, 80), (128,)]  # max-pool after each group
HIDDEN = 192


class Net(nn.Module):
    def __init__(self, n=len(CLASSES)):
        super().__init__()
        self.convs, self.bns, c = nn.ModuleList(), nn.ModuleList(), 1
        for group in CHANNELS:
            for o in group:
                self.convs.append(nn.Conv2d(c, o, 3, padding=1, bias=False))
                self.bns.append(nn.BatchNorm2d(o))
                c = o
        side = SIZE // 2 ** len(CHANNELS)
        self.fc1 = nn.Linear(c * side * side, HIDDEN)
        self.drop = nn.Dropout(0.35)
        self.fc2 = nn.Linear(HIDDEN, n)

    def forward(self, x):
        i = 0
        for group in CHANNELS:
            for _ in group:
                x = F.relu(self.bns[i](self.convs[i](x)))
                i += 1
            x = F.max_pool2d(x, 2)
        return self.fc2(self.drop(F.relu(self.fc1(x.flatten(1)))))


def load(root, split, dev):
    z = np.load(root / "data" / f"{split}.npz")
    return (torch.from_numpy(z["p"]).to(dev), torch.from_numpy(z["s"]).to(dev),
            torch.from_numpy(z["y"]).to(dev))


@torch.no_grad()
def evaluate(model, data, frac=1.0, bs=500):
    p, s, y = data
    model.eval()
    top1 = top3 = 0
    per = torch.zeros(len(CLASSES), device=y.device)
    for i in range(0, len(y), bs):
        sb = s[i:i + bs].long()
        if frac < 1:
            keep = ((sb > 0).sum(1) * frac).long().clamp(min=6)
            sb = torch.where(torch.arange(MAXP, device=y.device)[None] < keep[:, None], sb, 0)
        out = model(rasterize(p[i:i + bs].float(), sb, RADIUS))
        t = out.topk(3, 1).indices
        hit = t[:, 0] == y[i:i + bs]
        top1 += hit.sum().item()
        top3 += (t == y[i:i + bs, None]).any(1).sum().item()
        per += torch.bincount(y[i:i + bs][hit], minlength=len(CLASSES))
    n = len(y)
    return top1 / n, top3 / n, (per / torch.bincount(y, minlength=len(CLASSES))).tolist()


def train(root, epochs, bs=512):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1)
    tr, va = load(root, "train", dev), load(root, "val", dev)
    model = Net().to(dev)
    print(dev, "params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    n = len(tr[2])
    steps = n // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * steps, pct_start=0.15)
    best = 0
    (root / "out").mkdir(exist_ok=True)
    for ep in range(epochs):
        model.train()
        t0, tot = time.time(), 0.0
        perm = torch.randperm(n, device=dev)
        for k in range(steps):
            idx = perm[k * bs:(k + 1) * bs]
            with torch.no_grad():
                p, s, r, sh = augment(tr[0][idx].float(), tr[1][idx].long())
                x = rasterize(p, s, r, sh)
            loss = F.cross_entropy(model(x), tr[2][idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        a1, a3, _ = evaluate(model, va)
        print(f"epoch {ep + 1}/{epochs} loss {tot / steps:.3f} val top1 {a1:.4f} top3 {a3:.4f} "
              f"{time.time() - t0:.0f}s", flush=True)
        if a1 > best:
            best = a1
            torch.save(model.state_dict(), root / "out" / "model.pt")


# ---------------------------------------------------------------- export
def fold_and_quantise(model):
    """Fold batch-norm into the convolutions, quantise to int8 per output channel.

    Returns the blob for the browser and a float model holding the dequantised weights.
    """
    layers = []
    for conv, bn in zip(model.convs, model.bns):
        g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        layers.append((conv.weight * g[:, None, None, None], bn.bias - bn.running_mean * g))
    layers += [(model.fc1.weight, model.fc1.bias), (model.fc2.weight, model.fc2.bias)]
    blob, meta, deq = bytearray(), [], []
    for w, b in layers:
        w, b = w.detach().cpu().float(), b.detach().cpu().float()
        scale = w.flatten(1).abs().amax(1).clamp(min=1e-12) / 127
        q = (w / scale.view(-1, *[1] * (w.dim() - 1))).round().clamp(-127, 127).to(torch.int8)
        meta.append({"shape": list(w.shape)})
        blob += q.numpy().tobytes()
        blob += scale.numpy().astype("<f4").tobytes()
        blob += b.numpy().astype("<f4").tobytes()
        deq.append((q.float() * scale.view(-1, *[1] * (w.dim() - 1)), b))
    return bytes(blob), meta, deq


class Folded(nn.Module):
    def __init__(self, deq):
        super().__init__()
        self.deq = deq

    def forward(self, x):
        i = 0
        for group in CHANNELS:
            for _ in group:
                w, b = (t.to(x.device) for t in self.deq[i])
                x = F.relu(F.conv2d(x, w, b, padding=1))
                i += 1
            x = F.max_pool2d(x, 2)
        w, b = (t.to(x.device) for t in self.deq[i])
        x = F.relu(F.linear(x.flatten(1), w, b))
        w, b = (t.to(x.device) for t in self.deq[i + 1])
        return F.linear(x, w, b)


def strokes_of(p, s):
    out = []
    for k in range(1, int(s.max()) + 1):
        out.append([[int(x), int(y)] for x, y in p[s == k]])
    return out


def export(root):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Net().to(dev)
    model.load_state_dict(torch.load(root / "out" / "model.pt", map_location=dev, weights_only=True))
    model.eval()
    blob, meta, deq = fold_and_quantise(model)
    q = Folded(deq).eval()
    test = load(root, "test", dev)
    stats = {"test_images": len(test[2]), "train_images": len(CLASSES) * N_TRAIN,
             "params": sum(p.numel() for p in model.parameters())}
    for name, m in (("float", model), ("int8", q)):
        a1, a3, per = evaluate(m, test)
        stats[name] = {"top1": a1, "top3": a3}
    stats["per_class"] = per
    stats["partial"] = {str(f): dict(zip(("top1", "top3"), evaluate(q, test, f)[:2])) for f in (0.25, 0.5, 0.75)}
    print(json.dumps({k: v for k, v in stats.items() if k != "per_class"}), flush=True)

    p, s, y = (t.cpu().numpy() for t in test)
    (root / "out" / "weights.json").write_text(json.dumps(
        {"size": SIZE, "pad": PAD, "radius": RADIUS, "channels": CHANNELS, "classes": CLASSES,
         "layers": meta, "data": base64.b64encode(blob).decode(), "stats": stats}))
    # Gallery shown in the page: first 4 test drawings per class that the net gets right.
    examples, held = [], []
    pred = []
    with torch.no_grad():
        for i in range(0, len(y), 500):
            pred += q(rasterize(test[0][i:i + 500].float(), test[1][i:i + 500].long(), RADIUS)).argmax(1).tolist()
    for c in range(len(CLASSES)):
        ids = np.flatnonzero(y == c)
        good = [i for i in ids if pred[i] == c][:4]
        examples.append([strokes_of(p[i], s[i]) for i in good])
        # Test drawings not in the gallery, unfiltered, for the browser checks.
        held += [{"label": int(c), "python": int(pred[i]), "strokes": strokes_of(p[i], s[i])}
                 for i in [i for i in ids if i not in good][:10]]
    (root / "out" / "examples.json").write_text(json.dumps(examples, separators=(",", ":")))
    # Reference outputs for the JS parity check.
    ref = held[::5]
    with torch.no_grad():
        for r in ref:
            pts, sid = pack([list(zip(*st)) for st in r["strokes"]])
            x = rasterize(torch.tensor(pts[None]).float(), torch.tensor(sid[None]).long(), RADIUS)
            r2 = q.cpu()(x)[0] if dev == "cpu" else q(x.to(dev))[0].cpu()
            r["pixels"] = [round(v, 6) for v in x.flatten().tolist()]
            r["logits"] = [round(v, 5) for v in r2.tolist()]
    (root / "out" / "reference.json").write_text(json.dumps(ref))
    (root / "out" / "heldout.json").write_text(json.dumps(held))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "prepare", "train", "export", "all"])
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--epochs", type=int, default=24)
    a = ap.parse_args()
    for step in ["download", "prepare", "train", "export"] if a.step == "all" else [a.step]:
        if step == "train":
            train(a.root, a.epochs)
        else:
            {"download": download, "prepare": prepare, "export": export}[step](a.root)
