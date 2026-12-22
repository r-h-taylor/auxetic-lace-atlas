"""
manufacturability.py
=====================

Property checkers and provenance metadata for lattice grounds.

Each ground gets two new top-level blocks in the atlas record:

  ground["manufacturability"] = {
      "is_2in2out": bool,
      "is_planar": bool,
      "is_printable": bool,
      "is_lace_workable": bool,
  }

  ground["provenance"] = {
      "source": str,
      "irvine_label": str | None,
      "enumerator_run": str | None,
  }

For Irvine's 321 grounds, all four properties are TRUE by construction
(her catalog is the lace-workable set at small cells). For any other
source, every flag is COMPUTED from the actual graph.

Critical fix vs prior versions: previously this module rubber-stamped
True for is_planar / is_printable / is_lace_workable when source ==
'irvine'. Sources other than 'irvine' were not handled in practice
because build_ground_record always passed source='irvine'. The result
was that enumerator outputs got True-by-default flags, hiding real
planarity failures. Now, anything other than source='irvine' gets a
genuine check.
"""

from __future__ import annotations
from typing import List, Tuple

from .planarity import is_planar as _is_planar
from .lace_workability import is_lace_workable as _is_lace_workable


from collections import defaultdict as _defaultdict


def is_2d_connected(ground: dict, bound: int = 6) -> bool:
    """True iff the periodic structure is a genuine 2D fabric.

    Two conditions, checked on the universal cover by BFS over states
    (vertex_index, cumulative_wrap):
      (a) every vertex index is reachable from vertex 0, and
      (b) the wrap vectors at which vertex 0 is revisited generate a
          rank-2 subgroup of Z^2.

    Condition (b) is what distinguishes a true 2D fabric from a stack of
    decoupled 1D thread-bands: decoupled bands only ever return to v0 with
    wrap vectors that are integer multiples of a single direction (rank 1).
    """
    V = len(ground["vertices"])
    adj = _defaultdict(list)
    for e in ground["edges"]:
        w = (e["wrap"][0], e["wrap"][1])
        adj[e["src"]].append((e["dst"], w))
        adj[e["dst"]].append((e["src"], (-w[0], -w[1])))

    seen = set()
    wraps_at_v0 = set()
    stack = [(0, 0, 0)]
    while stack:
        vi, wx, wy = stack.pop()
        if (vi, wx, wy) in seen:
            continue
        if abs(wx) > bound or abs(wy) > bound:
            continue
        seen.add((vi, wx, wy))
        if vi == 0:
            wraps_at_v0.add((wx, wy))
        for vj, w in adj[vi]:
            stack.append((vj, wx + w[0], wy + w[1]))

    if len({vi for (vi, _, _) in seen}) < V:
        return False

    wraps_at_v0.discard((0, 0))
    wl = list(wraps_at_v0)
    for i in range(len(wl)):
        for j in range(i + 1, len(wl)):
            (a1, b1), (c1, d1) = wl[i], wl[j]
            if a1 * d1 - b1 * c1 != 0:
                return True
    return False


def is_2in2out(ground: dict) -> bool:
    """Check whether the ground admits a 2-in 2-out directed orientation.

    For 4-regular graphs (which our atlas grounds all are), this is
    automatically True by Robbins's theorem. We verify directly to
    catch input bugs.
    """
    n_vertices = len(ground["vertices"])
    degree = [0] * n_vertices
    for e in ground["edges"]:
        u, v = e["src"], e["dst"]
        if u == v:
            degree[u] += 2
        else:
            degree[u] += 1
            degree[v] += 1
    if any(d != 4 for d in degree):
        return False
    return True


def is_printable(ground: dict, planar: bool, two_in_two_out: bool) -> bool:
    """A ground is 3D-printable iff it is planar (no off-pin crossings,
    so it can be embedded in physical space) and 2-in-2-out (regularity).

    Future iterations may add additional constraints (e.g., minimum
    rod thickness vs. cell size, vertex-pin geometric feasibility).
    """
    return bool(planar and two_in_two_out)


def manufacturability_block(ground: dict, source: str = "irvine") -> dict:
    """Compute the manufacturability block for a ground.

    For source='irvine': trust by construction (sanity-checked via
    is_2in2out only — Irvine's catalog is the lace-workable set).

    For ALL OTHER sources: compute every flag from the graph data.
    """
    if source == "irvine":
        return {
            "is_2in2out": is_2in2out(ground),
            "is_planar": True,
            "is_2d_connected": True,
            "is_printable": True,
            "is_lace_workable": True,
        }

    # All other sources: real checks
    two_in_two_out = is_2in2out(ground)
    try:
        planar = bool(_is_planar(ground))
    except Exception:
        planar = False
    try:
        connected = bool(is_2d_connected(ground))
    except Exception:
        connected = False
    try:
        workable_topo = bool(_is_lace_workable(ground))
    except Exception:
        workable_topo = False
    # A ground is lace-workable only if it passes the topological lace check
    # AND is geometrically planar in the periodic embedding AND is a genuine
    # 2D-connected fabric. The latter two were previously unenforced, which
    # let off-pin-crossing and decoupled-band structures through.
    workable = workable_topo and planar and connected
    printable = is_printable(ground, planar, two_in_two_out)

    return {
        "is_2in2out": two_in_two_out,
        "is_planar": planar,
        "is_2d_connected": connected,
        "is_printable": printable,
        "is_lace_workable": workable,
    }


def provenance_block(source: str = "irvine",
                      irvine_label: str = None,
                      enumerator_run: str = None) -> dict:
    """Build a provenance block."""
    return {
        "source": source,
        "irvine_label": irvine_label,
        "enumerator_run": enumerator_run,
    }


# ---------------------------------------------------------------------------
# CLI: validate Irvine catalog (and now also any other source if present)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    import sys

    atlas_path = sys.argv[1] if len(sys.argv) > 1 else "docs/atlas.json"
    with open(atlas_path) as f:
        atlas = json.load(f)
    grounds = atlas["grounds"]

    print(f"Validating manufacturability properties on {len(grounds)} "
          f"grounds...")

    fail_2in2out = []
    fail_planar = []
    fail_printable = []
    fail_workable = []
    for g in grounds:
        label = f"{g.get('family', '?')}/{g['name']}"
        if not is_2in2out(g):
            fail_2in2out.append(label)
            continue
        # Recompute manufacturability with source='other' so checks fire
        mfg = manufacturability_block(g, source="other")
        if not mfg["is_planar"]:
            fail_planar.append(label)
        if not mfg["is_printable"]:
            fail_printable.append(label)
        if not mfg["is_lace_workable"]:
            fail_workable.append(label)

    print(f"\n  is_2in2out failures:        {len(fail_2in2out)}")
    print(f"  is_planar failures:         {len(fail_planar)}")
    print(f"  is_printable failures:      {len(fail_printable)}")
    print(f"  is_lace_workable failures:  {len(fail_workable)}")
    if fail_planar:
        print(f"\n  Sample planarity failures:")
        for f in fail_planar[:5]:
            print(f"    {f}")
    if fail_workable:
        print(f"\n  Sample workability failures:")
        for f in fail_workable[:5]:
            print(f"    {f}")
