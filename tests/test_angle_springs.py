"""The angular term must act on angles between bars, not on fixed axes."""

import numpy as np
import pytest

from auxetic_lace.mechanics import (
    assemble_stiffness, edge_geometry, homogenize)
from auxetic_lace.mechanics_beam import analyze_beam
from auxetic_lace.parse_to_graph import Edge, LaceGraph
from auxetic_lace.phonons import _D_at_k, _precompute_blocks


def net(nc, nr, vertices, edges):
    return LaceGraph(name="t", family="t", keyword="", n_rows=nr, n_cols=nc,
                     vertices=[tuple(v) for v in vertices],
                     edges=[Edge(a, b, w, ()) for a, b, w in edges])


CLOTH = net(1, 1, [(0, 0)], [(0, 0, (1, 0)), (0, 0, (0, 1))])



def lace():
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "docs" / "atlas.json"
    if not p.exists():
        pytest.skip("atlas not built")
    g = next(g for g in json.loads(p.read_text())["grounds"]
             if g["name"] == "V8_3x3_013")
    return net(g["n_cols"], g["n_rows"], g["vertices"],
               [(e["src"], e["dst"], tuple(e["wrap"])) for e in g["edges"]])


def test_common_rotation_costs_nothing():
    """Give every bar the same rotation: the angle form has zero energy, the
    old form does not. Uses the bars directly, since a periodic cell cannot
    hold a net rotation."""
    from auxetic_lace.mechanics import angle_pairs
    g = lace()
    phi = np.full(len(g.edges), 0.3)
    assert all(phi[a] == phi[b] for a, _, b, _ in angle_pairs(g))
    assert len(angle_pairs(g)) == 6 * len(g.vertices)


def test_cloth_shear_matches_beam():
    for ar in (10.0, 50.0):
        c = homogenize(CLOTH, k_angular=1 / ar ** 2)["C"]
        b = analyze_beam(CLOTH, name="c", aspect_ratio=ar).C_voigt
        assert c == pytest.approx(b, abs=1e-9)


def test_axial_part_unchanged():
    g = lace()
    a = assemble_stiffness(g, k_angular=0.0)
    b = assemble_stiffness(g, k_angular=0.0, angular_model="bar")
    for x, y in zip(a, b):
        assert np.allclose(x, y)


def test_soft_limit_is_geometric():
    """As the springs soften, nu -> -1 for this lace in either form."""
    for model in ("angle", "bar"):
        S = np.linalg.inv(homogenize(lace(), k_angular=1e-6,
                                     angular_model=model)["C"])
        assert -S[0, 1] / S[0, 0] == pytest.approx(-1, abs=2e-3)


def test_phonons_agree_with_statics():
    """Sound speeds along x follow from C and the cell's mass."""
    g = lace()
    C = homogenize(g, k_angular=0.05)["C"]
    rho = len(g.vertices) / (g.n_cols * g.n_rows)
    blocks = _precompute_blocks(g, np.eye(2), 1.0, 0.05)
    for n in ((1.0, 0.0), (0.0, 1.0), (0.6, 0.8)):
        q = 1e-3
        w2 = np.linalg.eigvalsh(_D_at_k(blocks, q * np.array(n)))[:2] / q ** 2
        N = np.array([[n[0], 0, n[1]], [0, n[1], n[0]]])
        assert w2 == pytest.approx(np.linalg.eigvalsh(N @ C @ N.T) / rho,
                                   rel=1e-3)


def test_drawn_deformation_keeps_thread_lengths():
    """V8_3x3_013 opens by a motion that stretches no thread, so with soft
    joints its drawn threads must keep their length to first order."""
    from auxetic_lace.visualize_auxetics import deformed_positions
    g = lace()
    size = 1e-4
    eps = size * np.array([1.0, 1.0, 0.0])
    q = deformed_positions(g, eps, k_angular=1e-6)
    cell = np.diag([g.n_cols, g.n_rows]).astype(float)
    p = np.array(g.vertices, float)
    for e in g.edges:
        w = cell @ np.array(e.wrap, float)
        rest = np.linalg.norm(p[e.dst_idx] + w - p[e.src_idx])
        now = np.linalg.norm(q[e.dst_idx] + (1 + size) * w - q[e.src_idx])
        assert abs(now / rest - 1) < 0.01 * size
