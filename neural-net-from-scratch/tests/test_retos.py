"""Ejecuta el cuaderno con las soluciones, vacío y con errores típicos. Uso: python tests/test_retos.py"""
import inspect
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

AQUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AQUI))
import numpy as np

import lab
import soluciones as s


def ejecutar(resuelto):
    nb = nbformat.read(AQUI / "retos.ipynb", as_version=4)
    for c in nb.cells:
        tags = c.metadata.get("tags", [])
        if not tags:
            continue
        tag = tags[0]
        if not resuelto:    # the committed notebook is already blank
            continue
        if tag in ("forward", "loss", "backward", "train"):
            comprobacion = c.source[c.source.index("lab.comprueba"):]
            c.source = f"from soluciones import {tag}\n{comprobacion}"
        elif tag == "capas":
            c.source = c.source.replace("CAPAS_ESPIRALES = []", f"CAPAS_ESPIRALES = {s.CAPAS_ESPIRALES}")
    NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(AQUI)}},
                   allow_errors=not resuelto).execute()
    return "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)


salida = ejecutar(True)
assert salida.count("✅") == 5 and "❌" not in salida, salida
assert (AQUI / "entrenamiento.gif").stat().st_size > 50_000
print("cuaderno resuelto: OK")
(AQUI / "entrenamiento.gif").unlink()

salida = ejecutar(False)
assert salida.count("sin hacer") == 5 and "✅" not in salida, salida
assert not (AQUI / "entrenamiento.gif").exists()
print("cuaderno vacío: OK")


def modifica(params, X, y, lr, epochs, forward, backward):
    for _ in range(epochs):
        for (W, b), (dW, db) in zip(params, backward(params, forward(params, X), y)):
            W -= lr * dW
            b -= lr * db
    return [params] * (epochs + 1)


def inestable(z, y):
    p = 1 / (1 + np.exp(-z))
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def sin_dividir(params, acts, y):
    return [(dW * len(y), db * len(y)) for dW, db in s.backward(params, acts, y)]


with np.errstate(all="ignore"):
    assert lab.comprueba_forward(s.forward) and lab.comprueba_loss(s.loss)
    assert not lab.comprueba_train(modifica, s.forward, s.backward, s.loss)
    assert not lab.comprueba_loss(inestable)
    assert not lab.comprueba_backward(sin_dividir, s.forward, s.loss)
    assert not lab.comprueba_espirales([2, 4, 1], s.train, s.forward, s.backward)
print("errores típicos detectados: OK")
