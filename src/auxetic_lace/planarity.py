"""
planarity.py
==============

Real planarity checker for periodic 4-regular graphs. Tests whether
the straight-line embedding (using the polyline data and wrap info)
has any edge crossings in the universal cover except at common
vertex endpoints.

For Irvine's catalog this is checked once and serves as a sanity
check (all should be planar by construction). For enumerator output
it's the principal filter that distinguishes "physically realizable
as lace" from "valid as an abstract graph but not embeddable without
crossings."

Algorithm:

  1. For each edge, expand its polyline into 2D coordinates including
     periodic wrap. An edge from src to (dst + wrap) becomes a
     sequence of straight line segments through the polyline points.
     Polyline points are in "extended" coordinates so they already
     account for wrap.

  2. For every pair of edges (i, j), test if any segment of edge i
     crosses any segment of edge j at a point that is not a shared
     vertex endpoint.

  3. Endpoint-on-segment cases (T-intersection): tested separately;
     a vertex of edge i lying on the interior of edge j's segment is
     also a crossing (would be a degree-5+ vertex in the planar
     drawing).

Returns True iff no crossings found.
"""

from __future__ import annotations
import math
from typing import List, Tuple


# Tolerance for floating-point comparisons.
EPS = 1e-9


# ---------------------------------------------------------------------------
# Segment geometry
# ---------------------------------------------------------------------------

def _orient(a, b, c) -> float:
    """Sign of the (signed) area of triangle abc.
    Positive if counter-clockwise, negative if clockwise, zero if colinear."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p) -> bool:
    """True iff p lies on segment a-b (assuming colinear), inclusive of endpoints."""
    return (min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
            and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def _segments_intersect_interior(a1, a2, b1, b2,
                                    endpoint_set: set) -> bool:
    """Test if segments a1-a2 and b1-b2 cross at a non-endpoint interior point.

    `endpoint_set` is a set of points (rounded tuples) that are considered
    legitimate shared endpoints — intersections AT these points don't count.

    Returns True iff there is a crossing strictly in the interior of at
    least one of the segments at a point not in endpoint_set.
    """
    o1 = _orient(a1, a2, b1)
    o2 = _orient(a1, a2, b2)
    o3 = _orient(b1, b2, a1)
    o4 = _orient(b1, b2, a2)

    # General case: segments straddle each other
    if ((o1 > EPS and o2 < -EPS) or (o1 < -EPS and o2 > EPS)) \
        and ((o3 > EPS and o4 < -EPS) or (o3 < -EPS and o4 > EPS)):
        # They cross at exactly one interior point. Compute it.
        # Parametric: a1 + t*(a2-a1) = b1 + u*(b2-b1)
        denom = (a2[0] - a1[0]) * (b2[1] - b1[1]) \
              - (a2[1] - a1[1]) * (b2[0] - b1[0])
        if abs(denom) < EPS:
            return False  # parallel; degenerate
        t = ((b1[0] - a1[0]) * (b2[1] - b1[1])
             - (b1[1] - a1[1]) * (b2[0] - b1[0])) / denom
        ix = a1[0] + t * (a2[0] - a1[0])
        iy = a1[1] + t * (a2[1] - a1[1])
        # Round to grid coordinates for endpoint set comparison
        key = (_round(ix), _round(iy))
        if key in endpoint_set:
            return False  # crossing happens to be at a shared vertex, OK
        return True

    # Colinear/touching cases: check if any endpoint of one segment lies on
    # the interior of the other. T-intersections.
    if abs(o1) < EPS and _on_segment(a1, a2, b1):
        key = (_round(b1[0]), _round(b1[1]))
        # If b1 is interior to a1-a2 (not at a1 or a2), it's a T-intersection
        if not _is_close(b1, a1) and not _is_close(b1, a2):
            return True
    if abs(o2) < EPS and _on_segment(a1, a2, b2):
        if not _is_close(b2, a1) and not _is_close(b2, a2):
            return True
    if abs(o3) < EPS and _on_segment(b1, b2, a1):
        if not _is_close(a1, b1) and not _is_close(a1, b2):
            return True
    if abs(o4) < EPS and _on_segment(b1, b2, a2):
        if not _is_close(a2, b1) and not _is_close(a2, b2):
            return True

    return False


def _is_close(p, q):
    return abs(p[0] - q[0]) < EPS and abs(p[1] - q[1]) < EPS


def _round(x):
    """Round to a grid-friendly precision for hashable equality."""
    return round(x, 6)


# ---------------------------------------------------------------------------
# Edge geometry from the periodic graph
# ---------------------------------------------------------------------------

def _edge_segments(ground: dict, edge_idx: int
                    ) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Return the geometric segments composing an edge.

    For an edge stored with src, dst, wrap, polyline:
      - The polyline points are in "extended" coordinates already
        accounting for wrap (Irvine convention).
      - For atlases lacking polyline data (e.g., minimally-built records),
        we synthesize a straight segment from src.coord to dst.coord+wrap.

    Returns list of segments [(p1, p2), ...].
    """
    e = ground["edges"][edge_idx]
    n_cols = ground["n_cols"]
    n_rows = ground["n_rows"]
    src_v = ground["vertices"][e["src"]]
    dst_v = ground["vertices"][e["dst"]]
    wrap = e["wrap"]
    # Coordinates of src and (dst + wrap) in extended (un-wrapped) coords.
    src = (float(src_v[0]), float(src_v[1]))
    dst_wrap = (float(dst_v[0]) + wrap[0] * n_cols,
                 float(dst_v[1]) + wrap[1] * n_rows)
    poly = e.get("polyline")
    if not poly or len(poly) < 2:
        # Synthesize straight segment
        return [(src, dst_wrap)]
    # Use polyline points as given. We trust they're in extended coordinates.
    pts = [(float(p[0]), float(p[1])) for p in poly]
    segs = []
    for i in range(len(pts) - 1):
        segs.append((pts[i], pts[i + 1]))
    return segs


def _vertex_endpoint_set(ground: dict) -> set:
    """All vertex coordinates including periodic copies that any edge visits.

    For each edge we record the rounded src and (dst + wrap) coordinates.
    These are the legitimate "endpoints" — intersections at any of these
    are vertex-touchings, not crossings.
    """
    n_cols = ground["n_cols"]
    n_rows = ground["n_rows"]
    pts = set()
    for e in ground["edges"]:
        sv = ground["vertices"][e["src"]]
        dv = ground["vertices"][e["dst"]]
        w = e["wrap"]
        src_pt = (_round(float(sv[0])), _round(float(sv[1])))
        dst_pt = (_round(float(dv[0]) + w[0] * n_cols),
                   _round(float(dv[1]) + w[1] * n_rows))
        pts.add(src_pt)
        pts.add(dst_pt)
    return pts


# ---------------------------------------------------------------------------
# The planarity checker
# ---------------------------------------------------------------------------


def _intersection_point(a, b, c, d):
    """Intersection point of two crossing segments. Assumes they cross."""
    denom = (b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0])
    if abs(denom) < EPS:
        return None
    t = ((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])) / denom
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def _segments_cross_off_pin(p1, p2, p3, p4) -> bool:
    """True iff segments (p1,p2) and (p3,p4) cross strictly interior to both."""
    o1 = _orient(p1, p2, p3)
    o2 = _orient(p1, p2, p4)
    o3 = _orient(p3, p4, p1)
    o4 = _orient(p3, p4, p2)
    return (((o1 > EPS and o2 < -EPS) or (o1 < -EPS and o2 > EPS))
            and ((o3 > EPS and o4 < -EPS) or (o3 < -EPS and o4 > EPS)))


def _max_wrap_extent(ground: dict) -> int:
    """Largest absolute wrap component over all edges (min 1)."""
    m = 1
    for e in ground["edges"]:
        w = e["wrap"]
        m = max(m, abs(w[0]), abs(w[1]))
    return m


def is_planar(ground: dict, tile_extent: int = None) -> bool:
    """Test planarity in the PERIODIC (toroidal) embedding.

    Tiles the unit cell into a (2R+1)x(2R+1) patch (R = max wrap magnitude by
    default) and tests all segment pairs for off-pin crossings across the
    patch. A crossing exactly on a pin (a tiled vertex) is a legitimate
    junction, not a violation. Only pairs with >=1 segment from the central
    cell are tested to avoid duplicate detection.
    """
    n_cols = ground["n_cols"]
    n_rows = ground["n_rows"]
    vertices = ground["vertices"]
    edges = ground["edges"]

    R = tile_extent if tile_extent is not None else _max_wrap_extent(ground)

    pins = set()
    for v in vertices:
        for ox in range(-R, R + 1):
            for oy in range(-R, R + 1):
                pins.add((_round(v[0] + ox * n_cols),
                          _round(v[1] + oy * n_rows)))

    segments = []
    for ox in range(-R, R + 1):
        for oy in range(-R, R + 1):
            dx = ox * n_cols
            dy = oy * n_rows
            for ei, e in enumerate(edges):
                polyline = e.get("polyline")
                if polyline and len(polyline) >= 2:
                    for si in range(len(polyline) - 1):
                        p1 = (polyline[si][0] + dx, polyline[si][1] + dy)
                        p2 = (polyline[si + 1][0] + dx, polyline[si + 1][1] + dy)
                        segments.append((p1, p2, ei, si, ox, oy))
                else:
                    src = vertices[e["src"]]
                    dst = vertices[e["dst"]]
                    wrap = e["wrap"]
                    p1 = (src[0] + dx, src[1] + dy)
                    p2 = (dst[0] + wrap[0] * n_cols + dx,
                          dst[1] + wrap[1] * n_rows + dy)
                    segments.append((p1, p2, ei, 0, ox, oy))

    n_segs = len(segments)
    for i in range(n_segs):
        s1 = segments[i]
        if (s1[4], s1[5]) != (0, 0):
            continue
        for j in range(n_segs):
            if i == j:
                continue
            s2 = segments[j]
            if s1[2] == s2[2] and s1[3] == s2[3]:
                continue
            if _segments_cross_off_pin(s1[0], s1[1], s2[0], s2[1]):
                pt = _intersection_point(s1[0], s1[1], s2[0], s2[1])
                if pt is None:
                    continue
                key = (_round(pt[0]), _round(pt[1]))
                if key not in pins:
                    return False
    return True
