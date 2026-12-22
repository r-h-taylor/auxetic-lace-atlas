"""
rebuild_catalogue.py
====================

Recompute every spring-dependent quantity in an atlas (spring block, moduli,
phonons, thermal response, summary) and optionally add new laces.

The values from the pre-December-2026 angular term are kept for comparison in
spring["legacy_bar_rotation"]. Beam, pore and humidity values of existing
grounds are left as they are.

    python3 rebuild_catalogue.py --input A.json --output B.json
    python3 rebuild_catalogue.py --input A.json --add new.json --output B.json

new.json is a list of [sweep_name, oriented ground] pairs, as produced from
auxetic_lace.orientation.workable_laces.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from add_pore_thermal import (compute_metrics, reconstruct_lacegraph,  # noqa: E402
                              update_summary_entry)
from auxetic_lace.build_atlas import (build_ground_record,  # noqa: E402
                                      compute_spring_for_ground)
from auxetic_lace.canonicalize import both_canonical  # noqa: E402
from auxetic_lace.compute_family import family_label  # noqa: E402
from auxetic_lace.phonons import dispersion_features  # noqa: E402
from auxetic_lace.thermal_response import thermal_response  # noqa: E402
from integrate_sweep_results import rebuild_summary  # noqa: E402
from recompute_moduli import recompute_block  # noqa: E402

NAME = re.compile(r"^V(\d+)_(\d+)x(\d+)_(\d+)$")
LEGACY = ("k_ang", "C_voigt", "nu_min", "nu_max", "classification")


def update(job):
    g, theta = job
    graph = reconstruct_lacegraph(g)
    old = g["spring"]
    legacy = old.get("legacy_bar_rotation") or {k: old[k] for k in LEGACY}
    g["spring"] = compute_spring_for_ground(graph, theta_grid=theta)
    recompute_block(g["spring"], theta)
    if "E_min" not in g["beam"]:
        recompute_block(g["beam"], theta)
    g["spring"]["legacy_bar_rotation"] = legacy
    g["phonon"] = dispersion_features(graph, k_angular=0.01)
    g["thermal"] = thermal_response(graph)
    return g


def create(job):
    sweep_name, raw, name, theta = job
    raw = dict(raw, name=name, family="")
    graph = reconstruct_lacegraph(raw)
    family = family_label(graph)
    graph.family = family
    g = build_ground_record(graph, name=name, family=family, theta_grid=theta,
                            thumbnail_dir="thumbnails", source="taylor")
    for block in (g["spring"], g["beam"]):
        recompute_block(block, theta)
    g.update(compute_metrics(graph))
    g["source"] = "taylor"
    g["traditional_name"] = "taylor_bobbin"
    g["provenance"].update(method="exhaustive_sweep", sweep_name=sweep_name)
    return g


def mean(values):
    v = [x for x in values or [] if x is not None]
    return sum(v) / len(v) if v else None


def std(values):
    m = mean(values)
    if m is None:
        return None
    v = [x for x in values if x is not None]
    return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5


def full_summary(atlas):
    summary = rebuild_summary(atlas)
    i = atlas["metadata"].get("beam_default_idx", 1)
    j = atlas["metadata"].get("spring_default_idx", 2)
    for s, g in zip(summary, atlas["grounds"]):
        b = g["beam"]
        for k in ("E_min", "E_max", "G_min", "G_max", "K"):
            s["beam_default_" + k] = b[k][i]
        s["beam_default_E_mean"] = mean(b["E_profile"][i])
        s["beam_default_nu_mean"] = mean(b["nu_profile"][i])
        s["beam_default_nu_std"] = std(b["nu_profile"][i])
        s["spring_default_nu_std"] = std(g["spring"]["nu_profile"][j])
        update_summary_entry(s, g)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--add")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    atlas = json.loads(Path(args.input).read_text())
    theta = atlas["metadata"]["theta_grid_deg"]
    with mp.Pool(args.jobs) as pool:
        grounds = pool.map(update, [(g, theta) for g in atlas["grounds"]], 4)
        if args.add:
            serial = defaultdict(int)
            for g in grounds:
                m = NAME.match(g["name"])
                if m:
                    key = tuple(map(int, m.groups()[:3]))
                    serial[key] = max(serial[key], int(m[4]))
            seen = {both_canonical(g)["lace_canonical"] for g in grounds}
            jobs = []
            for sweep_name, raw in json.loads(Path(args.add).read_text()):
                k = both_canonical(raw)["lace_canonical"]
                if k in seen:
                    continue
                seen.add(k)
                key = (len(raw["vertices"]), raw["n_rows"], raw["n_cols"])
                serial[key] += 1
                jobs.append((sweep_name, raw,
                             "V%d_%dx%d_%03d" % (*key, serial[key]), theta))
            grounds += pool.map(create, jobs, 4)
    for g in grounds:
        g.update(both_canonical(g))
    atlas["grounds"] = grounds
    meta = atlas["metadata"]
    meta["n_grounds"] = len(grounds)
    meta["n_taylor"] = sum(g.get("source") == "taylor" for g in grounds)
    meta["canonical_version"] = "v2"
    meta["spring_angular_model"] = "angle"
    atlas["summary"] = full_summary(atlas)
    Path(args.output).write_text(json.dumps(atlas, separators=(",", ":")))
    print(f"{len(grounds)} grounds written to {args.output}")


if __name__ == "__main__":
    main()
