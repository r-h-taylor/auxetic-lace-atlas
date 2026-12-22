"""Vibration of a net with unit mass at each joint, in the same spring model as auxetic_lace.phonons but for any cell."""
from itertools import combinations

import numpy as np

from .nets import strut_vectors

ANGLE_PAIR_WEIGHT = 1 / 8


def frequencies(net, p, L, k, k_ang=0.01):
    """Angular frequencies, sorted, for each wave vector in ``k``; shape (len(k), 2 * joints)."""
    n, k = net["n"], np.atleast_2d(k)
    d = strut_vectors(net, np.asarray(p, float), np.asarray(L, float))
    length = np.linalg.norm(d, axis=1)
    along, across = d / length[:, None], np.c_[-d[:, 1], d[:, 0]] / length[:, None] ** 2
    phase = np.exp(1j * k @ d.T)
    D = np.zeros((len(k), 2 * n, 2 * n), complex)

    def row(e, direction, origin_at_start):
        r = np.zeros((len(k), 2 * n), complex)
        i, j = net["I"][e], net["J"][e]
        near, far = (1, phase[:, e]) if origin_at_start else (phase[:, e].conj(), 1)
        for c in (0, 1):
            r[:, 2 * i + c] -= direction[c] * near
            r[:, 2 * j + c] += direction[c] * far
        return r

    for e in range(2 * n):
        r = row(e, along[e], True)
        D += r.conj()[:, :, None] * r[:, None, :] / length[e]
    for v in range(n):
        ends = [(net["eid"][4 * v + a], net["sg"][4 * v + a] > 0) for a in range(4)]
        turn = [row(e, across[e], start) for e, start in ends]
        for a, b in combinations(range(4), 2):
            r = turn[a] - turn[b]
            D += k_ang * ANGLE_PAIR_WEIGHT * r.conj()[:, :, None] * r[:, None, :]
    return np.sqrt(np.clip(np.linalg.eigvalsh(D), 0, None))


def summary(net, p, L, k_ang=0.01, grid=16, directions=36):
    """Slowest and fastest long-wave speeds, and the widest complete band gap as a share of its centre frequency."""
    p, L = np.asarray(p, float), np.asarray(L, float)
    s = np.sqrt(net["n"] / abs(np.linalg.det(L)))
    p, L = p * s, L * s
    t, small = np.pi * np.arange(directions) / directions, 1e-3
    speed = frequencies(net, p, L, small * np.c_[np.cos(t), np.sin(t)], k_ang)[:, :2] / small
    f = (np.arange(grid) + 0.5) / grid - 0.5
    w = frequencies(net, p, L, np.array([[a, b] for a in f for b in f]) @ (2 * np.pi * np.linalg.inv(L).T), k_ang)
    low, high = w[:, 1:].min(0), w[:, :-1].max(0)
    gap = float(((low - high) / ((low + high) / 2)).max())
    return dict(slowest=float(speed.min()), fastest=float(speed.max()), gap=max(0.0, gap))
