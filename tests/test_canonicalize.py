"""Tests for auxetic_lace.canonicalize."""

import json
import random
from pathlib import Path

import pytest

from auxetic_lace.canonicalize import (
    D4_OPERATIONS, graph_canonical, lace_canonical, net_canonical)

ALL = (lace_canonical, net_canonical, graph_canonical)


def make(nc, nr, vertices, edges):
    return {"n_cols": nc, "n_rows": nr, "vertices": [list(v) for v in vertices],
            "edges": [{"src": i, "dst": j, "wrap": list(w)} for i, j, w in edges]}


def random_ground(rng, nc=3, nr=3, n=5):
    """Random 2-in 2-out ground on distinct grid points."""
    pts = rng.sample([(c, r) for c in range(nc) for r in range(nr)], n)
    while True:
        heads = [i for i in range(n)] * 2
        rng.shuffle(heads)
        edges = [(i // 2, h, (rng.randint(-1, 1), rng.randint(-1, 1)))
                 for i, h in enumerate(heads)]
        if all(i != j or w != (0, 0) for i, j, w in edges):
            return make(nc, nr, pts, edges)


def transform(g, rng, op=None, shift=None, multiply=(1, 1)):
    """An equivalent description: symmetry, new origin, renumbering, supercell."""
    nc, nr = g["n_cols"], g["n_rows"]
    m = op or rng.choice(D4_OPERATIONS)
    sx, sy = shift or (rng.randint(-9, 9), rng.randint(-9, 9))
    f = lambda p: (m[0] * p[0] + m[1] * p[1], m[2] * p[0] + m[3] * p[1])
    NC, NR = (nc, nr) if m[0] else (nr, nc)
    NC, NR = NC * multiply[0], NR * multiply[1]
    pts, darts = [], []
    small = (NC // multiply[0], NR // multiply[1])
    for a in range(multiply[0]):
        for b in range(multiply[1]):
            for v in g["vertices"]:
                p = f(v)
                pts.append(((p[0] + sx + a * small[0]) % NC,
                            (p[1] + sy + b * small[1]) % NR))
            for e in g["edges"]:
                s, t, w = g["vertices"][e["src"]], g["vertices"][e["dst"]], e["wrap"]
                p = f(s)
                d = f((t[0] + w[0] * nc - s[0], t[1] + w[1] * nr - s[1]))
                darts.append((((p[0] + sx + a * small[0]) % NC,
                               (p[1] + sy + b * small[1]) % NR), d))
    rng.shuffle(pts)
    rng.shuffle(darts)
    where = {p: i for i, p in enumerate(pts)}
    edges = []
    for p, d in darts:
        q = (p[0] + d[0], p[1] + d[1])
        edges.append((where[p], where[q[0] % NC, q[1] % NR], (q[0] // NC, q[1] // NR)))
    return make(NC, NR, pts, edges)


@pytest.mark.parametrize("seed", range(150))
def test_invariant_under_equivalent_descriptions(seed):
    rng = random.Random(seed)
    g = random_ground(rng, rng.randint(2, 4), rng.randint(2, 4), rng.randint(2, 4))
    for fn in ALL:
        ref = fn(g)
        for _ in range(4):
            assert fn(transform(g, rng)) == ref


@pytest.mark.parametrize("seed", range(40))
def test_supercells(seed):
    rng = random.Random(seed)
    g = random_ground(rng, 3, 2, 3)
    big = transform(g, rng, multiply=rng.choice([(2, 1), (1, 2), (3, 1), (2, 2)]))
    assert lace_canonical(big) == lace_canonical(g)
    assert net_canonical(big) == net_canonical(g)


def test_stretched_net_is_a_different_net():
    """v1 rescaled every cell to a unit square."""
    square = make(1, 1, [(0, 0)], [(0, 0, (1, 0)), (0, 0, (0, 1))])
    stretched = make(2, 1, [(0, 0)], [(0, 0, (1, 0)), (0, 0, (0, 1))])
    assert lace_canonical(square) != lace_canonical(stretched)
    assert net_canonical(square) != net_canonical(stretched)
    assert graph_canonical(square) == graph_canonical(stretched)


def test_thread_direction():
    a = make(2, 1, [(0, 0), (1, 0)],
             [(0, 1, (0, 0)), (1, 0, (1, 0)), (0, 0, (0, 1)), (1, 1, (0, 1))])
    b = make(2, 1, [(0, 0), (1, 0)],
             [(0, 1, (0, 0)), (1, 0, (1, 0)), (0, 0, (0, 1)), (1, 1, (0, -1))])
    assert net_canonical(a) == net_canonical(b)
    assert lace_canonical(a) != lace_canonical(b)


def test_graph_ignores_drawing_and_cell_basis():
    rng = random.Random(1)
    for _ in range(40):
        g = random_ground(rng, 4, 4, 5)
        h = json.loads(json.dumps(g))
        h["vertices"] = [list(p) for p in rng.sample(
            [(c, r) for c in range(4) for r in range(4)], 5)]
        for e in h["edges"]:                      # shear the cell basis
            e["wrap"] = [e["wrap"][0] + 2 * e["wrap"][1], e["wrap"][1]]
        code_exists = __import__("auxetic_lace.canonicalize", fromlist=["x"])._graph_code(g)
        if code_exists is not None:
            assert graph_canonical(g) == graph_canonical(h)


def test_different_graphs_differ():
    square = make(1, 1, [(0, 0)], [(0, 0, (1, 0)), (0, 0, (0, 1))])
    kagome = make(2, 2, [(0, 0), (1, 0), (0, 1)],
                  [(0, 1, (0, 0)), (1, 2, (0, 0)), (2, 0, (0, 0)),
                   (1, 0, (1, 0)), (0, 2, (0, -1)), (2, 1, (-1, 1))])
    assert graph_canonical(square) != graph_canonical(kagome)


def test_rejects_unsupported_input():
    with pytest.raises(ValueError):
        lace_canonical(make(2, 2, [(0, 0), (2, 0)], [(0, 1, (0, 0))]))


ATLAS = Path(__file__).resolve().parents[1] / "docs" / "atlas.json"


@pytest.mark.skipif(not ATLAS.exists(), reason="atlas not built")
def test_same_net_means_same_stiffness():
    seen = {}
    for g in json.loads(ATLAS.read_text())["grounds"]:
        key = net_canonical(g)
        k = g["spring"]["K"][1:]     # [0] is zero joint stiffness: 0 or None
        if key in seen:
            assert k == pytest.approx(seen[key], rel=1e-8)
        seen.setdefault(key, k)
