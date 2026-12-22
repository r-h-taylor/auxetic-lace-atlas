"""
orientation.py
==============

All kiss-compatible thread directions of an undirected 4-regular net.

At each vertex the two bars opposite each other in cyclic order must be one
"in" and one "out". That links bars into strands; each strand can be reversed
on its own, so a net with s strands has 2**s candidate directions. Testing only
one of them (as the May 2026 ingestion did) wrongly rejects some nets and
misses laces that differ only in thread direction.
"""

from __future__ import annotations

from itertools import product
from math import atan2
from typing import Iterator, List

from .canonicalize import lace_canonical
from .lace_workability import is_lace_workable


def single_arcs(ground: dict) -> dict:
    """Keep one arc per bar where a generator lists both directions."""
    seen, edges = set(), []
    for e in ground["edges"]:
        w = tuple(e["wrap"])
        if ((e["src"], e["dst"], w) in seen
                or (e["dst"], e["src"], (-w[0], -w[1])) in seen):
            continue
        seen.add((e["src"], e["dst"], w))
        edges.append({"src": e["src"], "dst": e["dst"], "wrap": list(w)})
    return {"n_cols": ground["n_cols"], "n_rows": ground["n_rows"],
            "vertices": [list(v) for v in ground["vertices"]],
            "edges": edges, "lattice": [[1.0, 0.0], [0.0, 1.0]]}


def _vector(g, e):
    a, b = g["vertices"][e["src"]], g["vertices"][e["dst"]]
    return (b[0] + e["wrap"][0] * g["n_cols"] - a[0],
            b[1] + e["wrap"][1] * g["n_rows"] - a[1])


def _with_polylines(g):
    for e in g["edges"]:
        a, d = g["vertices"][e["src"]], _vector(g, e)
        e["polyline"] = [[a[0], a[1]], [a[0] + d[0], a[1] + d[1]]]
    return g


def orientations(net: dict) -> Iterator[dict]:
    """Yield every kiss-compatible orientation of a single-arc net."""
    n_e = len(net["edges"])
    at: List[list] = [[] for _ in net["vertices"]]
    for k, e in enumerate(net["edges"]):
        dx, dy = _vector(net, e)
        at[e["src"]].append((atan2(dy, dx), k, 0))
        at[e["dst"]].append((atan2(-dy, -dx), k, 1))
    link: List[list] = [[] for _ in range(n_e)]
    for ends in at:
        if len(ends) != 4:
            return
        ends.sort()
        for (_, p, s), (_, q, t) in ((ends[0], ends[2]), (ends[1], ends[3])):
            link[p].append((q, s == t))
            link[q].append((p, s == t))
    flip, strands = [None] * n_e, []
    for start in range(n_e):
        if flip[start] is not None:
            continue
        flip[start], stack, strand = False, [start], [start]
        while stack:
            p = stack.pop()
            for q, differ in link[p]:
                if flip[q] is None:
                    flip[q] = flip[p] ^ differ
                    stack.append(q)
                    strand.append(q)
                elif flip[q] != flip[p] ^ differ:
                    return
        strands.append(strand)
    for choice in product((False, True), repeat=len(strands)):
        f = list(flip)
        for reverse, strand in zip(choice, strands):
            if reverse:
                for k in strand:
                    f[k] = not f[k]
        edges = [{"src": e["dst"], "dst": e["src"],
                  "wrap": [-e["wrap"][0], -e["wrap"][1]]} if f[k]
                 else {"src": e["src"], "dst": e["dst"], "wrap": list(e["wrap"])}
                 for k, e in enumerate(net["edges"])]
        yield _with_polylines({**net, "edges": edges})


def workable_laces(ground: dict) -> List[dict]:
    """One oriented ground per distinct lace that can be worked on this net."""
    found = {}
    for g in orientations(single_arcs(ground)):
        if is_lace_workable(g):
            found.setdefault(lace_canonical(g), g)
    return list(found.values())
