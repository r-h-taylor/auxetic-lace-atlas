"""Move the joints and the cell of a net to make it auxetic in every direction."""
import ctypes as ct
from dataclasses import dataclass

import numpy as np

from ._native import build
from .nets import build_net, even_layout, is_drawing

_N, _D = 20, 80
_f, _i = ct.c_double, ct.c_int
_P = ct.POINTER(_f)


class _Net(ct.Structure):
    _fields_ = [("n", _i), ("I", _i * (2 * _N)), ("J", _i * (2 * _N)), ("H", (_f * 2) * (2 * _N)), ("eid", _i * _D),
                ("sg", _f * _D), ("nf", _i), ("fl", _i * _D), ("f", (_i * _D) * _D)] + [
                    (k, _f) for k in ("amin", "rmin", "cl", "k", "beta", "w")]


@dataclass(frozen=True)
class Model:
    """How struts and joints behave.

    ``fused=False``: bars on pins, with springs of stiffness ``k_ang`` between the bars at each joint (thread).
    ``fused=True``: struts of width ``width`` fused at the joints, which stretch, shear and bend (printed mesh).
    Lengths are in units of the joint spacing, the square root of the cell area per joint.
    """
    fused: bool = False
    k_ang: float = 0.01
    width: float = 0.08


@dataclass(frozen=True)
class Limits:
    min_angle_deg: float = 30.0
    shortest_over_longest: float = 0.3
    joint_to_strut_gap: float = 0.2


THREAD = Model(fused=False)
PRINTED = Model(fused=True)
_lib = None


def _library(model):
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(build("tuner", shared=True)))
        _lib.grad.restype = _f
        _lib.grad.argtypes = [ct.POINTER(_Net), _P, _P]
        _lib.report.argtypes = [ct.POINTER(_Net), _P, _f, _P, _P]
        _lib.setbeam.argtypes = [_f, _f, _f]
        _lib.setmodel.argtypes = [_i]
    _lib.setmodel(int(model.fused))
    _lib.setbeam(model.width, 0.0, 0.0)
    return _lib


def _pack(net, model, limits):
    if net["n"] > _N:
        raise ValueError(f"the tuner handles at most {_N} joints per cell")
    q = _Net()
    q.n = net["n"]
    for e in range(2 * net["n"]):
        q.I[e], q.J[e] = int(net["I"][e]), int(net["J"][e])
        q.H[e][0], q.H[e][1] = net["H"][e]
    for d in range(4 * net["n"]):
        q.eid[d], q.sg[d] = int(net["eid"][d]), net["sg"][d]
    q.nf = len(net["faces"])
    for a, face in enumerate(net["faces"]):
        q.fl[a] = len(face)
        for b, x in enumerate(face):
            q.f[a][b] = x
    q.amin, q.rmin = np.radians(limits.min_angle_deg + 0.5), limits.shortest_over_longest + 0.005
    q.cl, q.k, q.beta, q.w = limits.joint_to_strut_gap + 0.005, model.k_ang, 40, 200
    return q


def _right_handed(net, L):
    """Reverse the second cell vector if needed. Returns (net, L, flipped)."""
    if np.linalg.det(L) > 0:
        return net, L, False
    net = dict(net, H=net["H"] * [1, -1])
    return net, np.diag([1, -1]) @ L, True


def directional_modulus(C, steps=180):
    """Young's modulus over pulling directions."""
    t = np.pi * np.arange(steps) / steps
    a = np.c_[np.cos(t) ** 2, np.sin(t) ** 2, np.cos(t) * np.sin(t)]
    return 1 / np.einsum("ti,ij,tj->t", a, np.linalg.inv(C), a)


def evaluate(net, p, L, model=THREAD):
    """Poisson's ratio and modulus ranges, stiffness matrix and shape measures of one layout.

    For fused struts the modulus is a share of the solid material's modulus.
    """
    p, L = np.asarray(p, float), np.asarray(L, float)
    net, L, _ = _right_handed(net, L)
    lib, q = _library(model), _pack(net, model, Limits())
    x = np.r_[p.ravel(), L.ravel()]
    o, C = np.zeros(5), np.zeros((3, 3))
    if lib.report(q, x.ctypes.data_as(_P), model.k_ang, o.ctypes.data_as(_P), C.ctypes.data_as(_P)):
        return None
    E = directional_modulus(C)
    return dict(nu_worst=float(o[0]), nu_best=float(o[1]), E_min=float(E.min()), E_max=float(E.max()), min_angle_deg=float(np.degrees(o[2])),
                shortest_over_longest=float(o[3]), joint_to_strut_gap=float(o[4]), C=C)


def tune(code, shifts, model=THREAD, limits=Limits(), tries=20, starts=(), seed=0):
    """Lowest worst-direction nu found from ``starts`` and ``tries`` random layouts. Returns (p, L, evaluation) or None."""
    from scipy.optimize import minimize

    base = build_net(code, shifts)
    n = base["n"]
    p0, L0 = even_layout(base)
    net, L0, flipped = _right_handed(base, L0)
    back = np.diag([1, -1]) if flipped else np.eye(2)
    lib, q = _library(model), _pack(net, model, limits)
    rng = np.random.default_rng([seed] + [ord(c) for c in code])

    def descend(x, beta, steps):
        q.beta, g = beta, np.zeros(len(x))

        def f(y):
            y = y.copy()
            return lib.grad(q, y.ctypes.data_as(_P), g.ctypes.data_as(_P)), g.copy()
        return minimize(f, x, jac=True, method="L-BFGS-B",
                        options=dict(maxiter=steps, maxcor=20, ftol=1e-10, gtol=1e-7, maxls=30)).x

    def score(x):
        L = x[2 * n:].reshape(2, 2)
        if not (np.isfinite(x).all() and np.linalg.det(L) > 0):
            return np.inf
        s = np.sqrt(n / np.linalg.det(L))
        p, L = x[:2 * n].reshape(n, 2) * s, L * s
        r = evaluate(net, p, L, model)
        ok = (r and r["min_angle_deg"] >= limits.min_angle_deg and r["joint_to_strut_gap"] >= limits.joint_to_strut_gap
              and r["shortest_over_longest"] >= limits.shortest_over_longest and is_drawing(net, p, L))
        return r["nu_worst"] if ok else np.inf

    first = np.r_[p0.ravel(), L0.ravel()]
    queue = [np.r_[np.ravel(p), (back @ np.asarray(L)).ravel()] for p, L in starts]
    best, value = None, np.inf
    for t in range(len(queue) + tries):
        if t < len(queue):
            x = queue[t]
        elif best is not None and t % 2:
            x = best + rng.normal(0, 0.05 + 0.2 * rng.random(), len(first))
        else:
            x = first + rng.normal(0, 0.35 * rng.random(), len(first))
        x = descend(descend(x, 15, 120), 80, 200)
        v = score(x)
        if v < value:
            best, value = x, v
    if best is None:
        return None
    x = descend(best, 300, 400)
    if score(x) < value:
        best = x
    L = best[2 * n:].reshape(2, 2)
    s = np.sqrt(n / np.linalg.det(L))
    p, L = best[:2 * n].reshape(n, 2) * s, back @ (L * s)
    return p, L, evaluate(base, p, L, model)
