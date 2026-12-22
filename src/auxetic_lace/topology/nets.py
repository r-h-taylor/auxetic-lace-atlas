"""List 4-valent nets by topology and identify the topology of a drawn net."""
import subprocess
import tempfile
from collections import namedtuple
from math import atan2
from pathlib import Path

import numpy as np

from ._native import build

Topology = namedtuple("Topology", "n primitive smoothings symmetries code shifts")
Counts = namedtuple("Counts", "n minface rooted maps primitive workable workable_primitive laces weighted weighted_primitive")


def enumerate_nets(n, minface=3, want_nets=True):
    """All nets with ``n`` joints per cell. Returns (Counts, [Topology, ...])."""
    if not 1 <= n <= 11:
        raise ValueError("n must be between 1 and 11")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "nets.txt"
        cmd = [str(build("enumerate")), str(n), str(minface)] + ([str(out)] if want_nets else [])
        f = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.split()
        nets = []
        if want_nets:
            for line in out.read_text().splitlines():
                g = line.split()
                nets.append(Topology(int(g[0]), g[1] == "1", int(g[2]), int(g[3]), f"{g[0]} {g[5]}", g[6]))
    nets.sort(key=lambda t: t.code)  # the order of the ids in docs/topologies.json
    return Counts(*map(int, f[:8]), *map(float, f[8:])), nets


def dart_code(n, bonds):
    """Dart list of a drawn net. ``bonds`` holds (i, j, dx, dy), with (dx, dy) the step from joint i to joint j."""
    around = [[] for _ in range(n)]
    for k, (i, j, x, y) in enumerate(bonds):
        around[i].append((atan2(y, x), k, 0))
        around[j].append((atan2(-y, -x), k, 1))
    pos = {}
    for v, darts in enumerate(around):
        if len(darts) != 4:
            raise ValueError(f"joint {v} has {len(darts)} struts, not 4")
        for t, (_, k, e) in enumerate(sorted(darts)):
            pos[k, e] = 4 * v + t
    al = [0] * (4 * n)
    for k in range(len(bonds)):
        al[pos[k, 0]], al[pos[k, 1]] = pos[k, 1], pos[k, 0]
    return f"{n} {','.join(map(str, al))}"


def identify(codes):
    """Topology code of each dart list, after reduction to the primitive cell. Equal codes mean equal topology."""
    codes = list(codes)
    if any(int(c.split()[0]) > 20 for c in codes):
        raise ValueError("at most 20 joints per cell")
    out = subprocess.run([str(build("match"))], input="\n".join(codes) + "\n", check=True, capture_output=True, text=True)
    return out.stdout.splitlines()


def ground_code(ground):
    """Dart list of a ground from docs/atlas.json."""
    bonds = []
    for e in ground["edges"]:
        (x0, y0), (x1, y1) = e["polyline"][0], e["polyline"][-1]
        bonds.append((e["src"], e["dst"], x1 - x0, y1 - y0))
    return dart_code(ground["n_vertices"], bonds)


def from_ground(ground):
    """A ground from docs/atlas.json as drawn. Returns (net, p, L) in the form used by the geometry functions."""
    code = ground_code(ground)
    n = ground["n_vertices"]
    p = np.array(ground["vertices"], float)
    I = np.array([e["src"] for e in ground["edges"]])
    J = np.array([e["dst"] for e in ground["edges"]])
    H = np.array([e["wrap"] for e in ground["edges"]], float)
    d = np.array([np.subtract(e["polyline"][-1], e["polyline"][0]) for e in ground["edges"]], float)
    L = np.linalg.lstsq(H, d - (p[J] - p[I]), rcond=None)[0]
    if abs(p[J] - p[I] + H @ L - d).max() > 1e-9:
        raise ValueError(f"{ground['name']}: struts do not match the cell")
    around = [[] for _ in range(n)]
    for k, (x, y) in enumerate(d):
        around[I[k]].append((atan2(y, x), k, 1))
        around[J[k]].append((atan2(-y, -x), k, -1))
    ends = [end for darts in around for end in sorted(darts)]
    a = list(map(int, code.split()[1].split(",")))
    return dict(n=n, a=a, I=I, J=J, H=H, eid=np.array([k for _, k, _ in ends]), sg=np.array([float(s) for *_, s in ends]),
                faces=_faces(a)), p, L


def _faces(a):
    faces, seen = [], set()
    for d in range(len(a)):
        face, x = [], d
        while x not in seen:
            seen.add(x)
            face.append(x)
            y = a[x]
            x = y // 4 * 4 + (y + 1) % 4
        if face:
            faces.append(face)
    return faces


def build_net(code, shifts):
    """Arrays used by the geometry functions: strut ends I, J, cell shifts H, and the darts around joints and faces."""
    n, a = code.split()
    n = int(n)
    a = list(map(int, a.split(",")))
    H = np.array([list(map(int, x.split(":"))) for x in shifts.split(",")])
    e = [d for d in range(4 * n) if d < a[d]]
    eid, sg = np.zeros(4 * n, int), np.zeros(4 * n)
    for k, d in enumerate(e):
        eid[d], sg[d], eid[a[d]], sg[a[d]] = k, 1, k, -1
    return dict(n=n, a=a, H=H[e].astype(float), I=np.array([d // 4 for d in e]), J=np.array([a[d] // 4 for d in e]),
                eid=eid, sg=sg, faces=_faces(a))


def self_joined(code):
    """True if some joint is joined straight to its own copy in another cell. Such a net can never have nu = -1."""
    a = list(map(int, code.split()[1].split(",")))
    return any(d // 4 == x // 4 for d, x in enumerate(a))


def strut_vectors(net, p, L):
    return p[net["J"]] - p[net["I"]] + net["H"] @ L


def dart_angles(net, d):
    """Angle from each dart to the next one counterclockwise; reflex gaps come out negative."""
    k = np.arange(4 * net["n"])
    v = d[net["eid"]] * net["sg"][:, None]
    w = v[k // 4 * 4 + (k + 1) % 4]
    return np.arctan2(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0], (v * w).sum(1))


def barycentric(net, L):
    """Joint positions with every joint at the mean of its neighbours."""
    n = net["n"]
    K, b = np.zeros((n, n)), np.zeros((n, 2))
    for i, j, x in zip(net["I"], net["J"], net["H"] @ L):
        K[i, i] += 1
        K[j, j] += 1
        K[i, j] -= 1
        K[j, i] -= 1
        b[i] += x
        b[j] -= x
    p = np.zeros((n, 2))
    if n > 1:
        p[1:] = np.linalg.solve(K[1:, 1:], b[1:])
    return p


def even_layout(net):
    """Barycentric layout in the cell shape that makes strut lengths most even; one joint per unit area."""
    n = net["n"]
    d = strut_vectors(net, barycentric(net, np.eye(2)), np.eye(2))
    C = np.linalg.inv(d.T @ d)
    L = np.linalg.cholesky(C / np.sqrt(np.linalg.det(C))) * np.sqrt(n)
    p = barycentric(net, L)
    if dart_angles(net, strut_vectors(net, p, L)).sum() < 0:
        L = L @ np.diag([1, -1])
        p = barycentric(net, L)
    return p, L


def is_drawing(net, p, L):
    """True if no struts cross: darts keep their order round each joint and every face is a simple polygon."""
    d = strut_vectors(net, p, L)
    if np.linalg.norm(d, axis=1).min() < 1e-6:
        return False
    th = dart_angles(net, d)
    if abs(np.where(th < 0, th + 2 * np.pi, th).reshape(-1, 4).sum(1) - 2 * np.pi).max() > 1e-6:
        return False
    side = lambda u, v, w: (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    area = 0.0
    for f in net["faces"]:
        P = np.cumsum([d[net["eid"][x]] * net["sg"][x] for x in f], 0)
        k = len(P)
        area += 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1))
        for i in range(k):
            for j in range(i + 2, k):
                if i == 0 and j == k - 1:
                    continue
                a, b, c, e = P[i], P[(i + 1) % k], P[j], P[(j + 1) % k]
                if side(a, b, c) * side(a, b, e) <= 0 and side(c, e, a) * side(c, e, b) <= 0:
                    return False
    return abs(abs(area) - abs(np.linalg.det(L))) <= 1e-6 * abs(area)
