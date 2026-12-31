"""Train a dense digit classifier in pure NumPy and embed it into index.html.

The training set is MNIST plus synthetic "European" ones (with a flag, with or
without a base), which MNIST barely contains. The test set is MNIST alone.

Same recipe as a from-scratch network: params is a list of (W, b), tanh hidden
layers, hand-written backpropagation and mini-batch gradient descent.
"""
import argparse
import base64
import gzip
import hashlib
import json
import os
import pathlib
import re
import time
import urllib.request

# The matrices are small: with many BLAS threads training is about ten times slower.
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402  (must come after the thread setting)

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
LAYERS = [784, 144, 64, 10]
BATCH, EPOCHS, LR, MOMENTUM, DECAY, SEED = 128, 60, 0.08, 0.9, 1e-4, 42
EUROPEAN_ONES = 3000
SNAPSHOT_STEPS = [0, 20, 100]
SNAPSHOT_EPOCHS = [1, 4, 15, EPOCHS]
BOX, RADIUS, SS = 17.6, 1.15, 4  # preprocessing constants, same as in index.html


# ---------- data ----------
def load():
    DATA.mkdir(exist_ok=True)
    arrays = []
    for name, md5 in FILES.items():
        path = DATA / name
        if not path.exists():
            print("downloading", name)
            urllib.request.urlretrieve(MIRROR + name, path)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise SystemExit(f"{path} is corrupt (checksum mismatch); delete it and retry")
        raw = gzip.decompress(path.read_bytes())
        arrays.append(np.frombuffer(raw, np.uint8, offset=16 if "images" in name else 8))
    Xtr, ytr, Xte, yte = arrays
    scale = lambda X: X.reshape(-1, 784).astype(np.float32) / 255
    return scale(Xtr), ytr.astype(int), scale(Xte), yte.astype(int)


def augment(X, rng):
    """Random rotation, scale, shear, shift and stroke weight (bilinear resampling)."""
    n = len(X)
    u = lambda a: rng.uniform(-a, a, (n, 1)).astype(np.float32)
    angle, shear, sx, sy = u(0.22), u(0.18), 1 + u(0.14), 1 + u(0.14)
    cos, sin = np.cos(angle), np.sin(angle)
    g = np.arange(28, dtype=np.float32) - 13.5
    gx, gy = np.tile(g, 28), np.repeat(g, 28)
    x = (cos * gx - sin * gy + shear * gy) / sx + 13.5 + u(2.0)
    y = (sin * gx + cos * gy) / sy + 13.5 + u(2.0)

    padded = np.pad(X.reshape(n, 28, 28), ((0, 0), (1, 2), (1, 2))).reshape(n, -1)  # 31x31
    x, y = np.clip(x + 1, 0, 29), np.clip(y + 1, 0, 29)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = x - x0, y - y0
    i = y0 * 31 + x0
    take = lambda off: np.take_along_axis(padded, i + off, axis=1)
    out = ((take(0) * (1 - fx) + take(1) * fx) * (1 - fy)
           + (take(31) * (1 - fx) + take(32) * fx) * fy)
    return out ** np.exp(u(0.5))  # gamma < 1 thickens strokes, > 1 thins them


# ---------- synthetic European ones ----------
def rasterize(strokes, radius):
    """Python twin of rasterize() in index.html: polylines in grid pixels -> 28x28."""
    n = 28 * SS
    centres = (np.arange(n) + .5) / SS - .5
    hit = np.zeros((n, n), bool)
    for s in strokes:
        for a, b in zip(s[:-1], s[1:]):
            lo, hi = np.minimum(a, b) - radius, np.maximum(a, b) + radius
            i0, j0 = np.searchsorted(centres, lo)
            i1, j1 = np.searchsorted(centres, hi, side="right")
            px, py = centres[i0:i1] - a[0], centres[j0:j1, None] - a[1]
            dx, dy = b - a
            length = dx * dx + dy * dy
            u = np.clip((px * dx + py * dy) / length, 0, 1) if length else 0
            hit[j0:j1, i0:i1] |= (px - u * dx) ** 2 + (py - u * dy) ** 2 <= radius * radius
    return hit.reshape(28, SS, 28, SS).mean((1, 3))


def preprocess(strokes, radius=RADIUS):
    """Python twin of preprocess() in index.html."""
    points = np.concatenate(strokes)
    lo, hi = points.min(0), points.max(0)
    k = BOX / max(*(hi - lo), .08)
    placed = [(s - (lo + hi) / 2) * k + 14 for s in strokes]
    first = rasterize(placed, radius)
    g = np.arange(28)
    centre = np.array([first.sum(0) @ g, first.sum(1) @ g]) / first.sum()
    return rasterize([s + 14 - centre for s in placed], radius)


def european_one(rng):
    """A 1 with a flag of random length and angle, sometimes curved, sometimes with a base."""
    lean = rng.uniform(-.08, .12)
    top, bottom = np.array([.5 + lean, 0.]), np.array([.5 - lean, 1.])
    length, angle = rng.uniform(.1, .65), np.radians(rng.uniform(22, 70))  # angle from vertical
    tip = top + length * np.array([-np.sin(angle), np.cos(angle)])
    bend = (tip + top) / 2 + rng.uniform(-.04, .04, 2)
    strokes = [np.array([tip, bend, top, (top + bottom) / 2 + rng.uniform(-.02, .02, 2), bottom])]
    if rng.random() < .35:
        half = rng.uniform(.1, .28, 2)
        strokes.append(np.array([bottom - [half[0], 0], bottom + [half[1], 0]]))
    width = rng.uniform(.75, 1.2)
    return [(s + rng.normal(0, .008, s.shape)) * [width, 1] for s in strokes]


def european_ones(n, rng):
    X = [preprocess(european_one(rng), rng.uniform(.9, 1.5)).ravel() for _ in range(n)]
    return np.array(X, np.float32), np.ones(n, int)


# ---------- network ----------
def init(rng):
    return [(rng.normal(0, np.sqrt(1 / a), (a, b)).astype(np.float32), np.zeros((1, b), np.float32))
            for a, b in zip(LAYERS[:-1], LAYERS[1:])]


def forward(params, X):
    acts = [X]
    for i, (W, b) in enumerate(params):
        z = acts[-1] @ W + b
        acts.append(z if i == len(params) - 1 else np.tanh(z))
    return acts


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def backward(params, acts, y):
    delta = softmax(acts[-1])
    delta[np.arange(len(y)), y] -= 1
    delta /= len(y)
    grads = [None] * len(params)
    for i in reversed(range(len(params))):
        grads[i] = (acts[i].T @ delta, delta.sum(0, keepdims=True))
        if i:
            delta = (delta @ params[i][0].T) * (1 - acts[i] ** 2)
    return grads


def cross_entropy(z, y):
    return float(-np.mean(np.log(softmax(z)[np.arange(len(y)), y] + 1e-12)))


def accuracy(params, X, y):
    return float(np.mean(forward(params, X)[-1].argmax(1) == y))


# ---------- quantisation and export ----------
def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def quantize(params):
    """int8 weights with one scale per layer; biases stay float32."""
    packed, restored = [], []
    for W, b in params:
        scale = float(np.abs(W).max()) / 127
        q = np.round(W / scale).astype(np.int8)
        packed.append({"w": b64(q), "s": scale, "b": b64(b.astype("<f4"))})
        restored.append((q.astype(np.float64) * scale, b.astype(np.float64)))
    return packed, restored


def snapshot(step, params, Xte, yte):
    packed, restored = quantize(params)
    pred = forward(restored, Xte.astype(np.float64))[-1].argmax(1)
    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (yte, pred), 1)
    return {"step": step, "acc": float(np.mean(pred == yte)), "confusion": confusion.tolist(),
            "layers": packed}


def embed(model):
    page = ROOT / "index.html"
    html = page.read_text(encoding="utf-8")
    blob = json.dumps(model, separators=(",", ":"))
    html, n = re.subn(r'(<script id="model" type="application/json">).*?(</script>)',
                      lambda m: m[1] + blob + m[2], html, flags=re.S)
    if n != 1:
        raise SystemExit("index.html has no model placeholder")
    page.write_text(html, encoding="utf-8")
    print(f"embedded {len(blob) / 1e6:.2f} MB into {page.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    Xtr, ytr, Xte, yte = load()
    rng = np.random.default_rng(SEED)
    ones, labels = european_ones(EUROPEAN_ONES, np.random.default_rng(SEED + 1))
    Xtr, ytr = np.concatenate([Xtr, ones]), np.concatenate([ytr, labels])
    params = init(rng)
    velocity = [(np.zeros_like(W), np.zeros_like(b)) for W, b in params]
    per_epoch = len(Xtr) // BATCH
    total = per_epoch * args.epochs
    record = {0, 5, 10, 20, 50, 100, 200} | {per_epoch * e for e in range(1, args.epochs + 1)}
    wanted = {min(s, total) for s in SNAPSHOT_STEPS + [per_epoch * e for e in SNAPSHOT_EPOCHS]} | {total}

    history, snapshots, losses, step, start = [], [], [], 0, time.time()

    def observe():
        if step in record:
            loss = np.mean(losses) if losses else cross_entropy(forward(params, Xtr[:5000])[-1], ytr[:5000])
            history.append({"step": step, "seen": step * BATCH, "loss": round(float(loss), 5),
                            "acc": accuracy(params, Xte, yte)})
            losses.clear()
        if step in wanted:
            snapshots.append(snapshot(step, params, Xte, yte))

    observe()
    for epoch in range(args.epochs):
        order = rng.permutation(len(Xtr))
        for k in range(per_epoch):
            idx = order[k * BATCH:(k + 1) * BATCH]
            X, y = augment(Xtr[idx], rng), ytr[idx]
            acts = forward(params, X)
            losses.append(cross_entropy(acts[-1], y))
            grads = backward(params, acts, y)
            lr = LR * 0.5 * (1 + np.cos(np.pi * step / total)) + 1e-4
            velocity = [(MOMENTUM * vW - lr * (dW + DECAY * W), MOMENTUM * vb - lr * db)
                        for (vW, vb), (dW, db), (W, _) in zip(velocity, grads, params)]
            params = [(W + vW, b + vb) for (W, b), (vW, vb) in zip(params, velocity)]
            step += 1
            observe()
        print(f"epoch {epoch + 1:3d}  loss {history[-1]['loss']:.4f}  "
              f"test {history[-1]['acc']:.2%}  {time.time() - start:.0f}s", flush=True)

    float_acc = accuracy(params, Xte, yte)
    print(f"final test accuracy: float {float_acc:.2%}, int8 (what the page runs) {snapshots[-1]['acc']:.2%}")
    np.savez_compressed(DATA / "weights.npz", *[a for layer in params for a in layer])
    for s in snapshots:
        s["seen"] = s["step"] * BATCH
    embed({"europeanOnes": EUROPEAN_ONES, "sizes": LAYERS, "floatAcc": float_acc, "params": sum(W.size + b.size for W, b in params),
           "history": history, "snapshots": snapshots})


if __name__ == "__main__":
    main()
