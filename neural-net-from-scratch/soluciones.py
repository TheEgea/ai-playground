"""Soluciones de los retos. No lo abras antes de intentarlo."""
import numpy as np

CAPAS_ESPIRALES = [2, 32, 32, 1]


def forward(params, X):
    acts = [X]
    for i, (W, b) in enumerate(params):
        z = acts[-1] @ W + b
        acts.append(z if i == len(params) - 1 else np.tanh(z))
    return acts


def loss(z, y):
    return float(np.mean(np.logaddexp(0, z) - y * z))


def backward(params, acts, y):
    delta = (np.exp(-np.logaddexp(0, -acts[-1])) - y) / len(y)
    grads = [None] * len(params)
    for i in reversed(range(len(params))):
        grads[i] = (acts[i].T @ delta, delta.sum(0, keepdims=True))
        if i:
            delta = (delta @ params[i][0].T) * (1 - acts[i]**2)
    return grads


def train(params, X, y, lr, epochs, forward, backward):
    history = [params]
    for _ in range(epochs):
        grads = backward(params, forward(params, X), y)
        params = [(W - lr * dW, b - lr * db) for (W, b), (dW, db) in zip(params, grads)]
        history.append(params)
    return history
