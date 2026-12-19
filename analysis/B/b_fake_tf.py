"""TEST-ONLY numpy stand-in for the five TensorFlow/Keras names that adaptive_threshold.py imports.

Purpose: exercise the REAL `AdaptiveThresholdSelector` code (pandas handling, smoothing, mask, predict, +gamma)
on a machine without TensorFlow.  The "network" is a 1-hidden-layer ReLU MLP trained with Adam in numpy; it is
NOT numerically comparable with Keras.  Anything produced with it is tagged protocol dir `P2fake` and must never
be reported as a P2 result.  Activated only by `b_rescore.py --fake-tf`.
"""
from __future__ import annotations

import sys
import types

import numpy as np


class _Sym:
    def __init__(self, shape=None, layer=None, parent=None):
        self.shape, self.layer, self.parent = shape, layer, parent


def Input(shape):
    return _Sym(shape=shape)


class Dense:
    def __init__(self, units, activation=None):
        self.units, self.activation = units, activation

    def __call__(self, sym):
        return _Sym(shape=(self.units,), layer=self, parent=sym)


class Adam:
    def __init__(self, learning_rate=0.001):
        self.lr = learning_rate


class EarlyStopping:
    def __init__(self, monitor="val_loss", min_delta=0.0, patience=0, restore_best_weights=False):
        self.min_delta, self.patience, self.restore = min_delta, patience, restore_best_weights


class _Hist:
    def __init__(self):
        self.history = {"loss": [], "val_loss": []}


class Model:
    def __init__(self, inputs, outputs):
        out_layer = outputs.layer
        hid_sym = outputs.parent
        self.hidden = hid_sym.layer.units
        self.in_dim = inputs.shape[0]
        assert out_layer.units == 1
        self.p = None
        self.lr = 1e-3

    def compile(self, optimizer, loss):
        self.lr = optimizer.lr

    def _init(self):
        r = np.random.RandomState(np.random.randint(0, 2 ** 31 - 1))
        s1, s2 = np.sqrt(6 / (self.in_dim + self.hidden)), np.sqrt(6 / (self.hidden + 1))
        self.p = [r.uniform(-s1, s1, (self.in_dim, self.hidden)), np.zeros(self.hidden),
                  r.uniform(-s2, s2, (self.hidden, 1)), np.zeros(1)]

    def _fwd(self, x):
        h = np.maximum(x @ self.p[0] + self.p[1], 0)
        return h, h @ self.p[2] + self.p[3]

    def fit(self, x, y, batch_size, epochs, verbose, callbacks, validation_split):
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        n_val = int(len(x) * validation_split)
        xt, yt, xv, yv = (x[:len(x) - n_val], y[:len(x) - n_val], x[len(x) - n_val:], y[len(x) - n_val:])
        if self.p is None:
            self._init()
        m = [np.zeros_like(a) for a in self.p]
        v = [np.zeros_like(a) for a in self.p]
        t = 0
        hist = _Hist()
        es = callbacks[0] if callbacks else None
        best, best_p, wait = np.inf, None, 0
        for _ in range(epochs):
            perm = np.random.permutation(len(xt))
            for i in range(0, len(xt), batch_size):
                b = perm[i:i + batch_size]
                h, o = self._fwd(xt[b])
                g = 2 * (o - yt[b]) / len(b)
                gw2, gb2 = h.T @ g, g.sum(0)
                gh = (g @ self.p[2].T) * (h > 0)
                grads = [xt[b].T @ gh, gh.sum(0), gw2, gb2]
                t += 1
                for k, gr in enumerate(grads):
                    m[k] = 0.9 * m[k] + 0.1 * gr
                    v[k] = 0.999 * v[k] + 0.001 * gr * gr
                    self.p[k] = self.p[k] - self.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-7)
            hist.history["loss"].append(float(np.mean((self._fwd(xt)[1] - yt) ** 2)))
            vl = float(np.mean((self._fwd(xv)[1] - yv) ** 2)) if n_val else hist.history["loss"][-1]
            hist.history["val_loss"].append(vl)
            if es is not None:
                if vl < best - es.min_delta:
                    best, wait, best_p = vl, 0, [a.copy() for a in self.p]
                else:
                    wait += 1
                    if wait > es.patience:
                        break
        if es is not None and es.restore and best_p is not None:
            self.p = best_p
        return hist

    def predict(self, x, verbose=0):
        return self._fwd(np.asarray(x, dtype=np.float32))[1]


def install() -> None:
    names = ["tensorflow", "tensorflow.keras", "tensorflow.keras.models", "tensorflow.keras.layers",
             "tensorflow.keras.optimizers", "tensorflow.keras.callbacks"]
    for n in names:
        sys.modules[n] = types.ModuleType(n)
    sys.modules["tensorflow.keras.models"].Model = Model
    sys.modules["tensorflow.keras.layers"].Dense = Dense
    sys.modules["tensorflow.keras.layers"].Input = Input
    sys.modules["tensorflow.keras.optimizers"].Adam = Adam
    sys.modules["tensorflow.keras.callbacks"].EarlyStopping = EarlyStopping
    sys.modules["tensorflow"].__fake__ = True
