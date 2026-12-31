"""A small neural network in pure NumPy, with its loss landscape and descent path."""
import argparse

import matplotlib.pyplot as plt
import numpy as np

HIDDEN, EPOCHS, LEARNING_RATE = 16, 6000, 0.5


def make_moons(n, noise, rng):
    """Two interleaving half circles."""
    t = np.linspace(0, np.pi, n // 2)
    X = np.vstack([np.column_stack([np.cos(t), np.sin(t)]),
                   np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])])
    y = np.repeat([0.0, 1.0], n // 2)[:, None]
    return X + rng.normal(0, noise, X.shape), y


SHAPES = [(2, HIDDEN), (1, HIDDEN), (HIDDEN, HIDDEN), (1, HIDDEN), (HIDDEN, 1), (1, 1)]


def unpack(w):
    """Split the flat weight vector into W1, b1, W2, b2, W3, b3."""
    parts, start = [], 0
    for shape in SHAPES:
        size = shape[0] * shape[1]
        parts.append(w[start:start + size].reshape(shape))
        start += size
    return parts


def init_weights(rng):
    return np.concatenate([
        rng.normal(0, np.sqrt(1 / rows), rows * cols) if rows > 1 else np.zeros(cols)
        for rows, cols in SHAPES])


def forward(w, X):
    W1, b1, W2, b2, W3, b3 = unpack(w)
    a1 = np.tanh(X @ W1 + b1)
    a2 = np.tanh(a1 @ W2 + b2)
    return a1, a2, a2 @ W3 + b3          # the last value is the logit


def loss(w, X, y):
    """Binary cross-entropy, computed from the logits for numerical stability."""
    z = forward(w, X)[2]
    return np.mean(np.logaddexp(0, z) - y * z)


def gradient(w, X, y):
    """Backpropagation."""
    _, _, W2, _, W3, _ = unpack(w)
    a1, a2, z = forward(w, X)
    d3 = (1 / (1 + np.exp(-z)) - y) / len(y)
    d2 = (d3 @ W3.T) * (1 - a2**2)
    d1 = (d2 @ W2.T) * (1 - a1**2)
    grads = [X.T @ d1, d1.sum(0), a1.T @ d2, d2.sum(0), a2.T @ d3, d3.sum(0)]
    return np.concatenate([g.ravel() for g in grads])


def check_gradient(w, X, y, eps=1e-6):
    """Compare every analytic partial derivative with a central difference."""
    numeric = np.array([(loss(w + eps * e, X, y) - loss(w - eps * e, X, y)) / (2 * eps)
                        for e in np.eye(len(w))])
    analytic = gradient(w, X, y)
    return np.linalg.norm(analytic - numeric) / np.linalg.norm(analytic + numeric)


def train(X, y, w):
    path = [w.copy()]
    for _ in range(EPOCHS):
        w = w - LEARNING_RATE * gradient(w, X, y)
        path.append(w.copy())
    return np.array(path)


def project(path):
    """PCA of the trajectory (via SVD), centred on the final weights."""
    centred = path - path.mean(axis=0)
    _, s, Vt = np.linalg.svd(centred, full_matrices=False)
    directions = Vt[:2]
    explained = (s[:2]**2).sum() / (s**2).sum()
    coords = (path - path[-1]) @ directions.T
    return directions, coords, explained


def plot(X, y, path, save):
    w = path[-1]
    fig = plt.figure(figsize=(18, 5.5), layout="constrained")

    ax = fig.add_subplot(1, 3, 1)
    ax.plot([loss(p, X, y) for p in path])
    ax.set(title="Training loss", xlabel="Epoch", ylabel="Loss", yscale="log")

    ax = fig.add_subplot(1, 3, 2)
    gx, gy = np.meshgrid(np.linspace(X[:, 0].min() - .4, X[:, 0].max() + .4, 250),
                         np.linspace(X[:, 1].min() - .4, X[:, 1].max() + .4, 250))
    z = forward(w, np.c_[gx.ravel(), gy.ravel()])[2].reshape(gx.shape)
    ax.contourf(gx, gy, z > 0, cmap="RdYlBu_r", alpha=.6)
    ax.scatter(*X.T, c=y.ravel(), cmap="RdYlBu_r", edgecolors="k")
    accuracy = np.mean((forward(w, X)[2] > 0) == y)
    ax.set_title(f"Decision boundary (training accuracy {accuracy:.1%})")

    # Loss on the plane w_final + a*d1 + b*d2, which holds most of the trajectory.
    directions, coords, explained = project(path)
    pad = 0.15 * np.ptp(coords, axis=0)
    a = np.linspace(coords[:, 0].min() - pad[0], coords[:, 0].max() + pad[0], 50)
    b = np.linspace(coords[:, 1].min() - pad[1], coords[:, 1].max() + pad[1], 50)
    A, B = np.meshgrid(a, b)
    surface = np.array([[loss(w + i * directions[0] + j * directions[1], X, y) for i in a] for j in b])
    # The path is drawn ON the surface: each point is the projection of a real step.
    on_plane = [loss(w + c @ directions, X, y) for c in coords]

    ax = fig.add_subplot(1, 3, 3, projection="3d", computed_zorder=False)
    ax.plot_surface(A, B, np.log10(surface), cmap="viridis", alpha=.85, linewidth=0)
    ax.plot(*coords.T, np.log10(on_plane), color="red", lw=2.5, label="gradient descent")
    ax.scatter(*coords[0], np.log10(on_plane[0]), color="red", s=50, label="start")
    ax.scatter(*coords[-1], np.log10(on_plane[-1]), color="black", marker="*", s=120, label="end")
    ax.view_init(elev=38, azim=-125)
    ax.set(title=f"Loss landscape, PCA plane ({explained:.0%} of path variance)",
           xlabel="PC1", ylabel="PC2", zlabel="log10 loss")
    ax.legend(loc="upper left")

    if save:
        fig.savefig(save, dpi=110)
        print(f"Plots saved to {save}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Train a small neural net from scratch.")
    parser.add_argument("--save", help="save the figure to this file")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    X, y = make_moons(400, 0.12, rng)
    w = init_weights(rng)
    print(f"Gradient check, relative error over all {len(w)} weights: {check_gradient(w, X, y):.1e}")
    path = train(X, y, w)
    print(f"Loss: {loss(path[0], X, y):.3f} -> {loss(path[-1], X, y):.3f}")
    print(f"Training accuracy: {np.mean((forward(path[-1], X)[2] > 0) == y):.1%}")
    plot(X, y, path, args.save)


if __name__ == "__main__":
    main()
