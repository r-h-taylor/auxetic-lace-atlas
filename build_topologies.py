#!/usr/bin/env python3
"""Build docs/topologies.json and docs/topologies.csv.

  python3 build_topologies.py --reuse    list the nets again, keep the stored joint positions, recompute every number
  python3 build_topologies.py --fill     as --reuse, and tune whatever has no stored positions yet
  python3 build_topologies.py            also tune every net from new random starts (one to two hours on two cores)

The stored positions come from the longest runs so far, so a full rebuild with few tries can give slightly worse layouts;
--improve starts from the stored ones and keeps whichever is better.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from auxetic_lace.topology import nets, stretch, tune, vibration  # noqa: E402

LISTED = 8          # nets are listed one by one up to this many joints per cell
STRONG = -0.9       # the stretch range is followed for printed layouts at least this good
LOOSE = tune.Limits(min_angle_deg=15.0)
STRICT = tune.Limits(min_angle_deg=30.0)
STATES = 13


def rounded(a, k=7):
    return np.round(np.asarray(a, float), k).tolist()


def layout(net, p, L, model, limits):
    p, L = np.asarray(rounded(p)), np.asarray(rounded(L))
    r = tune.evaluate(net, p, L, model)
    assert r and nets.is_drawing(net, p, L), "stored layout is not a valid drawing"
    out = {"pins": p.tolist(), "cell": L.tolist(), "min_angle_rule_deg": limits.min_angle_deg}
    out.update({k: round(r[k], 4) for k in ("nu_worst", "nu_best", "min_angle_deg", "shortest_over_longest", "joint_to_strut_gap")})
    if model.fused:
        out.update(E_min=float(f"{r['E_min']:.4g}"), E_max=float(f"{r['E_max']:.4g}"), solid=round(solid_share(net, p, L), 4))
    return out


def add_stretch(net, lay):
    """Usable stretch, with positions at evenly spaced states for the animation."""
    states, i0, ends = stretch.follow(net, lay["pins"], lay["cell"])
    start = states[i0]["L"]
    lam = lambda s: np.linalg.svd(np.linalg.solve(start, s["L"]))[1]
    lay["closes_by"] = round(float(1 - lam(states[0]).max()), 3)
    lay["opens_by"] = round(float(lam(states[-1]).min() - 1), 3)
    lay["ends"] = ends
    at = np.array([s["stretch"] for s in states])
    lo, hi = at.min(), at.max()
    left = max(1, round((STATES - 1) * -lo / (hi - lo))) if lo < 0 else 0
    want = np.r_[np.linspace(lo, 0, left + 1)[:-1], np.linspace(0, hi, STATES - left)]
    pick = sorted({int(abs(at - w).argmin()) for w in want} | {i0})
    lay["states"] = [{"stretch": round(states[k]["stretch"], 4), "pins": rounded(states[k]["p"], 4), "cell": rounded(states[k]["L"], 4)}
                     for k in pick]


def vibration_of(net, p, L):
    v = vibration.summary(net, p, L)
    return {"wave_slowest": round(v["slowest"], 4), "wave_fastest": round(v["fastest"], 4), "band_gap": round(v["gap"], 4)}


def solid_share(net, p, L):
    """Share of the area covered by struts, without correcting for overlap at the joints."""
    s = np.sqrt(net["n"] / abs(np.linalg.det(L)))
    return float(np.linalg.norm(nets.strut_vectors(net, p, L), axis=1).sum() * s * tune.PRINTED.width / net["n"])


def one_ground(g):
    net, p, L = nets.from_ground(g)
    r = tune.evaluate(net, p, L, tune.PRINTED)
    return dict({"id": f"{g['family']}/{g['name']}", "source": g["source"], "joints": net["n"], "nu_worst": round(r["nu_worst"], 4),
                 "nu_best": round(r["nu_best"], 4), "E_min": float(f"{r['E_min']:.4g}"), "E_max": float(f"{r['E_max']:.4g}"),
                 "solid": round(solid_share(net, p, L), 4)}, **vibration_of(net, p, L))


def one_net(job):
    row, old, tries, fill = job
    net = nets.build_net(row["code"], row["shifts"])
    old = old or {}
    best = {}
    for name, model, limits in (("thread", tune.THREAD, LOOSE), ("thread_30", tune.THREAD, STRICT), ("printed", tune.PRINTED, STRICT)):
        have = old.get(name)
        cand = [(have["pins"], have["cell"])] if have else []
        if tries and not (fill and have):
            seeds = cand + [(best[k]["pins"], best[k]["cell"]) for k in best]
            z = tune.tune(row["code"], row["shifts"], model, limits, tries=tries, starts=seeds, seed=1)
            cand += [z[:2]] if z else []
        if cand:
            best[name] = min((layout(net, p, L, model, limits) for p, L in cand), key=lambda r: r["nu_worst"])
    if "printed" in best:
        y = best["printed"]
        y.update(vibration_of(net, y["pins"], y["cell"]))
        if y["nu_worst"] < STRONG:
            add_stretch(net, y)
    if not best:
        p, L = nets.even_layout(net)
        best["even"] = {"pins": rounded(p), "cell": rounded(L)}
    row["layouts"] = best
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--fill", action="store_true")
    ap.add_argument("--improve", action="store_true")
    ap.add_argument("--tries", type=int, default=20)
    ap.add_argument("--count-to", type=int, default=0, help="recount nets up to this size (11 takes a few minutes)")
    ap.add_argument("--docs", type=Path, default=ROOT / "docs")
    a = ap.parse_args()
    target = a.docs / "topologies.json"
    prior = json.loads(target.read_text()) if target.exists() else {"nets": [], "counts": []}
    old = {r["code"]: r for r in prior["nets"]} if (a.reuse or a.improve or a.fill) else {}

    atlas = json.loads((a.docs / "atlas.json").read_text())["grounds"]
    drawn = {}
    for g, code in zip(atlas, nets.identify(nets.ground_code(g) for g in atlas)):
        drawn.setdefault(code, []).append(f"{g['family']}/{g['name']}")

    rows, counts = [], {c["joints"]: c for c in prior["counts"]}
    for n in range(1, max(LISTED, a.count_to) + 1):
        c, found = nets.enumerate_nets(n, want_nets=n <= LISTED)
        counts[n] = {"joints": n, "nets": c.primitive, "workable_as_lace": c.workable_primitive, "laces": c.laces,
                     "in_atlas": sum(int(k.split()[0]) == n for k in drawn)}
        for i, t in enumerate(sorted((t for t in found if t.primitive), key=lambda t: t.code), 1):
            faces = sorted(len(f) for f in nets.build_net(t.code, t.shifts)["faces"])
            exact = "impossible" if nets.self_joined(t.code) else old.get(t.code, {}).get("exact_nu_minus_1", "not found")
            rows.append({"id": f"T{n}_{i:03d}", "joints": n, "faces": faces, "symmetries": t.symmetries, "lace_smoothings": t.smoothings,
                         "self_joined": nets.self_joined(t.code), "exact_nu_minus_1": exact,
                         "atlas_grounds": drawn.get(t.code, []), "code": t.code, "shifts": t.shifts})
    for n, c in counts.items():
        c["in_atlas"] = sum(int(k.split()[0]) == n for k in drawn)

    jobs = [(r, old.get(r["code"], {}).get("layouts"), 0 if a.reuse else a.tries, a.fill) for r in rows]
    with mp.get_context("spawn").Pool() as pool:
        rows = []
        for r in pool.imap(one_net, jobs):
            rows.append(r)
            if len(rows) % 25 == 0 and not a.reuse:
                print(f"{len(rows)} of {len(jobs)} nets", flush=True)
        grounds = pool.map(one_ground, atlas, chunksize=16)

    data = {"metadata": {
        "listed_up_to_joints": LISTED, "k_ang": tune.THREAD.k_ang, "strut_width": tune.PRINTED.width,
        "length_unit": "joint spacing: the square root of the cell area per joint",
        "stretch_ends_when": "nu > -0.8 in the worst direction, or a joint comes within 0.12 of another strut, or an angle falls below 12 degrees",
        "atlas_topologies": len(drawn), "atlas_grounds": len(atlas)},
        "counts": [counts[n] for n in sorted(counts)], "nets": rows}
    target.write_text(json.dumps(data, separators=(",", ":")) + "\n")

    keep = ("nu_worst", "nu_best", "E_min", "E_max", "solid", "wave_slowest", "wave_fastest", "band_gap")
    tuned = [dict({"id": r["id"], "joints": r["joints"], "in_catalog": bool(r["atlas_grounds"])}, **{k: r["layouts"]["printed"][k] for k in keep})
             for r in rows if "printed" in r["layouts"]]
    overview = {"strut_width": tune.PRINTED.width, "k_ang_vibration": tune.THREAD.k_ang, "nets_listed": len(rows),
                "nets_in_catalog": sum(bool(r["atlas_grounds"]) for r in rows), "listed_up_to_joints": LISTED,
                "atlas_topologies": len(drawn), "grounds": grounds, "nets": tuned}
    (a.docs / "overview.json").write_text(json.dumps(overview, separators=(",", ":")) + "\n")

    with open(a.docs / "topologies.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "joints", "faces", "self_joined", "exact_nu_minus_1", "atlas_grounds"]
                   + [f"{m}_{k}" for m in ("thread", "thread_30", "printed") for k in ("nu_worst", "nu_best", "min_angle_deg")]
                   + [f"printed_{k}" for k in ("E_min", "E_max", "solid", "wave_slowest", "wave_fastest", "band_gap", "closes_by", "opens_by")])
        for r in rows:
            y = r["layouts"]
            w.writerow([r["id"], r["joints"], " ".join(map(str, r["faces"])), r["self_joined"], r["exact_nu_minus_1"], len(r["atlas_grounds"])]
                       + [y.get(m, {}).get(k, "") for m in ("thread", "thread_30", "printed") for k in ("nu_worst", "nu_best", "min_angle_deg")]
                       + [y.get("printed", {}).get(k, "") for k in ("E_min", "E_max", "solid", "wave_slowest", "wave_fastest", "band_gap", "closes_by", "opens_by")])
    print(f"{len(rows)} nets, {sum('printed' in r['layouts'] for r in rows)} tuned as printed meshes -> {target}")


if __name__ == "__main__":
    main()
