"""Datos, comprobaciones y dibujos del cuaderno de retos. Aquí no están las respuestas."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


# ---------- datos y pesos ----------
def lunas(n=400, ruido=0.12, semilla=42):
    rng = np.random.default_rng(semilla)
    t = np.linspace(0, np.pi, n // 2)
    X = np.vstack([np.column_stack([np.cos(t), np.sin(t)]),
                   np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])])
    return X + rng.normal(0, ruido, X.shape), np.repeat([0.0, 1.0], n // 2)[:, None]


def espirales(n=400, ruido=0.02, semilla=42):
    rng = np.random.default_rng(semilla)
    r = np.linspace(0.1, 1, n // 2)
    t = r * 3 * np.pi
    brazo = np.column_stack([r * np.cos(t), r * np.sin(t)])
    X = np.vstack([brazo, -brazo])
    return X + rng.normal(0, ruido, X.shape), np.repeat([0.0, 1.0], n // 2)[:, None]


def pesos(capas, semilla=42):
    """Lista de (W, b), una por capa. `capas` es, por ejemplo, [2, 16, 16, 1]."""
    rng = np.random.default_rng(semilla)
    return [(rng.normal(0, np.sqrt(1 / a), (a, b)), np.zeros((1, b)))
            for a, b in zip(capas[:-1], capas[1:])]


def acierto(params, X, y, forward):
    return float(np.mean((forward(params, X)[-1] > 0) == y))


# ---------- comprobaciones ----------
def _comprueba(nombre, prueba):
    try:
        fallo = prueba()
    except NotImplementedError:
        fallo = "todavía está sin hacer."
    except Exception as e:
        fallo = f"ha dado un error: {type(e).__name__}: {e}"
    print(f"❌ {nombre}: {fallo}" if fallo else f"✅ {nombre}: correcto")
    return not fallo


_P = [(np.array([[0.5, -0.3], [0.2, 0.8]]), np.array([[0.1, -0.2]])),
      (np.array([[1.0], [-1.5]]), np.array([[0.3]]))]
_X = np.array([[1.0, 2.0], [-1.0, 0.5], [0.0, 0.0]])


def comprueba_forward(forward):
    def prueba():
        acts = forward(_P, _X)
        if len(acts) != 3:
            return f"tiene que devolver 3 elementos (X, capa oculta, salida) y devuelve {len(acts)}."
        for i, (a, forma) in enumerate(zip(acts, [(3, 2), (3, 2), (3, 1)])):
            if np.shape(a) != forma:
                return f"el elemento {i} tiene forma {np.shape(a)} y debería ser {forma}."
        if not np.allclose(acts[1][0], [0.76159416, 0.80049902], atol=1e-6):
            return "la capa oculta no da lo esperado. ¿Orden de la multiplicación, b y tanh?"
        if not np.allclose(acts[2].ravel(), [-0.13915438, -0.68448835, 0.69573097], atol=1e-6):
            return "la salida no da lo esperado. La última capa va sin tanh ni sigmoide."
    return _comprueba("forward", prueba)


def comprueba_loss(loss):
    def prueba():
        z, y = np.array([[0.0], [2.0], [-3.0]]), np.array([[1.0], [1.0], [0.0]])
        valor = loss(z, y)
        if np.shape(valor) != ():
            return f"tiene que devolver un solo número, no algo de forma {np.shape(valor)}."
        if not np.isclose(valor, 0.28954, atol=1e-4):
            return f"da {valor:.5f} en el ejemplo y no es lo esperado. ¿Es la media? ¿z es el logit?"
        with np.errstate(all="ignore"):
            extremo = loss(np.array([[1000.0]]), np.array([[0.0]]))
        if not np.isclose(extremo, 1000):
            return f"con z=1000 da {extremo} en vez de 1000: se desborda. Mira np.logaddexp."
    return _comprueba("loss", prueba)


def comprueba_backward(backward, forward, loss, capas=(2, 4, 3, 1)):
    def prueba():
        X, y = lunas(20)
        params = pesos(list(capas), semilla=1)
        grads = backward(params, forward(params, X), y)
        if len(grads) != len(params):
            return f"tiene que devolver {len(params)} pares (dW, db) y devuelve {len(grads)}."
        eps = 1e-6
        for capa, par in enumerate(params):
            for k, nombre in enumerate(("dW", "db")):
                if np.shape(grads[capa][k]) != par[k].shape:
                    return f"{nombre} de la capa {capa + 1} tiene forma {np.shape(grads[capa][k])} y debería ser {par[k].shape}."
                numerico = np.zeros_like(par[k])
                for i in np.ndindex(par[k].shape):
                    original = par[k][i]
                    par[k][i] = original + eps
                    arriba = loss(forward(params, X)[-1], y)
                    par[k][i] = original - eps
                    abajo = loss(forward(params, X)[-1], y)
                    par[k][i] = original
                    numerico[i] = (arriba - abajo) / (2 * eps)
                if not np.allclose(grads[capa][k], numerico, rtol=1e-4, atol=1e-7):
                    razon = np.median(np.abs(grads[capa][k]) / (np.abs(numerico) + 1e-12))
                    extra = " Sale 20 veces más grande: falta dividir entre el número de ejemplos." if np.isclose(razon, 20, rtol=.05) else ""
                    return f"{nombre} de la capa {capa + 1} no coincide con la derivada numérica.{extra}"
    return _comprueba("backward", prueba)


def comprueba_train(train, forward, backward, loss):
    def prueba():
        X, y = lunas(40)
        params = pesos([2, 4, 1], semilla=2)
        copia = [(W.copy(), b.copy()) for W, b in params]
        historia = train(params, X, y, 0.1, 5, forward, backward)
        if len(historia) != 6:
            return f"con 5 épocas la historia tiene que tener 6 elementos (el inicial y 5) y tiene {len(historia)}."
        if any(not np.array_equal(a, b) for p, q in zip(params, copia) for a, b in zip(p, q)):
            return "has modificado los params de entrada. Crea arrays nuevos en vez de usar -=."
        if any(not np.array_equal(a, b) for p, q in zip(historia[0], copia) for a, b in zip(p, q)):
            return "el primer elemento de la historia tiene que ser el punto de partida."
        esperado = params[0][0] - 0.1 * backward(params, forward(params, X), y)[0][0]
        if not np.allclose(historia[1][0][0], esperado):
            return "el primer paso no es peso - lr * gradiente."
        if not loss(forward(historia[-1], X)[-1], y) < loss(forward(params, X)[-1], y):
            return "la pérdida no baja."
    return _comprueba("train", prueba)


def comprueba_espirales(capas, train, forward, backward):
    def prueba():
        if not capas:
            return "todavía está sin hacer."
        if capas[0] != 2 or capas[-1] != 1:
            return "la primera capa tiene que ser 2 (x, y) y la última 1."
        X, y = espirales()
        conseguido = acierto(train(pesos(capas), X, y, 0.3, 8000, forward, backward)[-1], X, y, forward)
        if not conseguido >= 0.97:
            return f"acierta el {conseguido:.0%} y hace falta un 97 %. Prueba con otra forma."
    return _comprueba("espirales", prueba)


# ---------- dibujos ----------
def _rejilla(X, n=150):
    gx, gy = np.meshgrid(np.linspace(X[:, 0].min() - .3, X[:, 0].max() + .3, n),
                         np.linspace(X[:, 1].min() - .3, X[:, 1].max() + .3, n))
    return gx, gy, np.c_[gx.ravel(), gy.ravel()]


def frontera(params, X, y, forward, titulo="", ax=None):
    ax = ax or plt.subplots(figsize=(5, 4))[1]
    gx, gy, puntos = _rejilla(X)
    ax.contourf(gx, gy, forward(params, puntos)[-1].reshape(gx.shape) > 0, cmap="RdYlBu_r", alpha=.6)
    ax.scatter(*X.T, c=y.ravel(), cmap="RdYlBu_r", edgecolors="k", s=18)
    ax.set_title(titulo)
    return ax


def curvas(historias, X, y, forward, loss):
    """Una curva de pérdida por cada entrada {etiqueta: historia}."""
    ax = plt.subplots(figsize=(7, 4))[1]
    for etiqueta, historia in historias.items():
        ax.plot([loss(forward(p, X)[-1], y) for p in historia], label=etiqueta)
    ax.set(xlabel="época", ylabel="pérdida", yscale="log")
    ax.legend()


def _plano(w):
    return np.concatenate([a.ravel() for par in w for a in par])


def _desplano(v, molde):
    salida, i = [], 0
    for par in molde:
        nuevo = []
        for a in par:
            nuevo.append(v[i:i + a.size].reshape(a.shape))
            i += a.size
        salida.append(tuple(nuevo))
    return salida


def pelicula(historia, X, y, forward, loss, fichero="entrenamiento.gif", fotogramas=60):
    """La frontera doblándose y, al lado, el punto bajando por el paisaje de pérdida."""
    molde = historia[-1]
    camino = np.array([_plano(p) for p in historia])
    _, s, Vt = np.linalg.svd(camino - camino.mean(0), full_matrices=False)
    d = Vt[:2]
    c = (camino - camino[-1]) @ d.T

    def altura(coord):
        return np.log10(loss(forward(_desplano(camino[-1] + coord @ d, molde), X)[-1], y) + 1e-12)

    margen = .15 * np.ptp(c, axis=0)
    a, b = (np.linspace(c[:, k].min() - margen[k], c[:, k].max() + margen[k], 35) for k in (0, 1))
    A, B = np.meshgrid(a, b)
    Z = np.array([[altura(np.array([i, j])) for i in a] for j in b])
    # Más fotogramas al principio, que es cuando más cambia.
    pasos = np.unique((np.linspace(0, 1, fotogramas)**2.5 * (len(historia) - 1)).round().astype(int))
    z = np.array([altura(c[i]) for i in range(len(historia))])

    fig = plt.figure(figsize=(11, 4.6))
    ax1, ax2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2, projection="3d", computed_zorder=False)
    fig.subplots_adjust(left=.05, right=.97, wspace=.1)
    ax2.plot_surface(A, B, Z, cmap="viridis", alpha=.8, linewidth=0)
    linea, = ax2.plot([], [], [], color="red", lw=2.5)
    punto, = ax2.plot([], [], [], "o", color="red", ms=8)
    ax2.set_title(f"Paisaje de pérdida (proyección, {(s[:2]**2).sum() / (s**2).sum():.0%} del camino)")
    ax2.view_init(elev=38, azim=-125)
    ax2.set_zlabel("log10 pérdida")

    def dibuja(k):
        i = pasos[k]
        ax1.clear()
        frontera(historia[i], X, y, forward, f"época {i}", ax1)
        linea.set_data_3d(c[:i + 1, 0], c[:i + 1, 1], z[:i + 1])
        punto.set_data_3d([c[i, 0]], [c[i, 1]], [z[i]])

    FuncAnimation(fig, dibuja, frames=len(pasos)).save(fichero, writer="pillow", fps=10, dpi=80)
    plt.close(fig)
    return fichero
