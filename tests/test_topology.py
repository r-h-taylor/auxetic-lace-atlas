import json
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from auxetic_lace.topology import nets, stretch, tune, vibration

pytestmark = pytest.mark.skipif(not any(map(shutil.which, ("cc", "gcc", "clang"))), reason="needs a C compiler")
DATA = Path(__file__).resolve().parents[1] / "docs" / "topologies.json"


def exact_rooted(n_max):
    """Rooted 4-valent maps on the torus, from T = 1 + 3tT^2 and the weight -(1/12) ln(2 - T)."""
    T = [Fraction(1)]
    for k in range(1, n_max + 1):
        T.append(3 * sum(T[i] * T[k - 1 - i] for i in range(k)))
    u, power, log = [Fraction(0)] + T[1:], [Fraction(1)] + [Fraction(0)] * n_max, [Fraction(0)] * (n_max + 1)
    for m in range(1, n_max + 1):
        power = [sum(power[i] * u[k - i] for i in range(k + 1)) for k in range(n_max + 1)]
        log = [a + b / m for a, b in zip(log, power)]
    return [4 * k * log[k] / 12 for k in range(n_max + 1)]


def test_count_matches_exact_series():
    want = exact_rooted(6)
    for n in range(1, 7):
        assert nets.enumerate_nets(n, minface=1, want_nets=False)[0].rooted == want[n]


def test_repeated_cells_account_for_all_others():
    # weighted count of all nets with n joints = sum over d | n of sigma(d)/d * primitive nets with n/d joints
    c = {n: nets.enumerate_nets(n, want_nets=False)[0] for n in range(1, 9)}
    for n in c:
        total = sum(sum(k for k in range(1, d + 1) if d % k == 0) / d * c[n // d].weighted_primitive
                    for d in range(1, n + 1) if n % d == 0)
        assert c[n].weighted == pytest.approx(total)
    assert [c[n].primitive for n in range(1, 9)] == [1, 0, 2, 4, 13, 36, 102, 316]


def test_every_listed_net_can_be_worked_as_lace():
    for n in range(1, 9):
        c = nets.enumerate_nets(n, want_nets=False)[0]
        assert c.workable == c.maps


def test_identify_ignores_cell_choice_and_mirror():
    square = nets.dart_code(1, [(0, 0, 1, 0), (0, 0, 0, 1)])
    double = nets.dart_code(2, [(0, 1, 1, 0), (1, 0, 1, 0), (0, 0, 0, 1), (1, 1, 0, 1)])
    a, b = nets.identify([square, double])
    assert a == b
    t = [t for t in nets.enumerate_nets(6)[1] if t.primitive][7]
    al = list(map(int, t.code.split()[1].split(",")))
    turn = lambda d: d // 4 * 4 + (-d) % 4
    mirror = [0] * 24
    for d, e in enumerate(al):
        mirror[turn(d)] = turn(e)
    assert nets.identify([t.code])[0] == nets.identify([f"6 {','.join(map(str, mirror))}"])[0]


def test_printed_model_of_square_grid():
    # stretch modulus t, shear modulus t^3 / 2 for thin struts at unit spacing
    net = nets.build_net("1 2,3,0,1", "1:0,0:1,-1:0,0:-1")
    C = tune.evaluate(net, np.zeros((1, 2)), np.eye(2), tune.Model(fused=True, width=0.02))["C"]
    assert C[0, 0] == pytest.approx(0.02, rel=1e-6)
    assert C[2, 2] == pytest.approx(0.02 ** 3 / 2, rel=5e-3)
    assert abs(C[0, 1]) < 1e-9


def test_vibration_matches_phonon_module():
    atlas = DATA.with_name("atlas.json")
    if not atlas.exists() or atlas.stat().st_size < 1000:
        pytest.skip("docs/atlas.json not available")
    grounds = json.loads(atlas.read_text())["grounds"]
    f = (np.arange(16) + 0.5) / 16 - 0.5
    for g in grounds[::97]:
        net, p, L = nets.from_ground(g)
        k = np.array([[a, b] for a in f for b in f]) @ (2 * np.pi * np.linalg.inv(L).T)
        assert vibration.frequencies(net, p, L, k)[:, :2].max() == pytest.approx(g["phonon"]["acoustic_max"], abs=1e-9)


def kagome():
    from_list = {t.code: t for t in nets.enumerate_nets(3)[1]}
    code = "3 4,8,6,10,0,9,2,11,1,5,3,7"
    return code, from_list[code].shifts


def test_tuner_finds_twisted_kagome():
    pytest.importorskip("scipy")
    p, L, r = tune.tune(*kagome(), tries=4)
    assert r["nu_worst"] == pytest.approx(-0.941, abs=2e-3)
    assert r["nu_best"] == pytest.approx(r["nu_worst"], abs=1e-3)
    net = nets.build_net(*kagome())
    states, i0, _ = stretch.follow(net, p, L)
    assert states[i0]["stretch"] == pytest.approx(0, abs=1e-9)
    # stays at nu = -1 while it opens and closes
    assert all(abs(s["nu_worst"] + 1) < 1e-4 for s in states if abs(s["stretch"]) < 0.1)


@pytest.mark.skipif(not DATA.exists(), reason="docs/topologies.json not built")
def test_published_data():
    d = json.loads(DATA.read_text())
    listed = {t.code for n in range(1, 7) for t in nets.enumerate_nets(n)[1] if t.primitive}
    assert listed == {r["code"] for r in d["nets"] if r["joints"] <= 6}
    assert len({r["id"] for r in d["nets"]}) == len(d["nets"]) == 474
    for r in d["nets"]:
        net = nets.build_net(r["code"], r["shifts"])
        for name, model in (("thread", tune.THREAD), ("thread_30", tune.THREAD), ("printed", tune.PRINTED)):
            y = r["layouts"].get(name)
            if y:
                p, L = np.array(y["pins"]), np.array(y["cell"])
                e = tune.evaluate(net, p, L, model)
                assert nets.is_drawing(net, p, L), r["id"]
                assert e["nu_worst"] == pytest.approx(y["nu_worst"], abs=1e-3), r["id"]
                assert e["min_angle_deg"] >= y["min_angle_rule_deg"], r["id"]
            if y and name == "printed":
                assert e["E_min"] == pytest.approx(y["E_min"], rel=2e-3), r["id"]
        if r["self_joined"]:
            assert r["exact_nu_minus_1"] == "impossible"
