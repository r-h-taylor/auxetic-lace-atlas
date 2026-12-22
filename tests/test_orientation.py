from auxetic_lace.canonicalize import net_canonical
from auxetic_lace.lace_workability import is_lace_workable
from auxetic_lace.orientation import orientations, single_arcs, workable_laces

CLOTH = {"n_cols": 1, "n_rows": 1, "vertices": [[0, 0]],
         "edges": [{"src": 0, "dst": 0, "wrap": [1, 0]},
                   {"src": 0, "dst": 0, "wrap": [0, 1]},
                   {"src": 0, "dst": 0, "wrap": [-1, 0]},
                   {"src": 0, "dst": 0, "wrap": [0, -1]}]}


def test_double_arcs_are_merged():
    assert len(single_arcs(CLOTH)["edges"]) == 2


def test_every_strand_can_be_reversed():
    # two straight threads: four directions, all related by symmetry
    out = list(orientations(single_arcs(CLOTH)))
    assert len(out) == 4
    assert len({net_canonical(g) for g in out}) == 1


def test_results_are_workable():
    # vertical and diagonal threads
    g = {"n_cols": 1, "n_rows": 1, "vertices": [[0, 0]],
         "edges": [{"src": 0, "dst": 0, "wrap": [0, 1]},
                   {"src": 0, "dst": 0, "wrap": [1, 1]}]}
    for h in workable_laces(g):
        assert is_lace_workable(h)
