"""Write docs/atlas_features.csv: one flat row per ground, default settings.

    python3 export_features_csv.py [docs/atlas.json] [docs/atlas_features.csv]
"""

import csv
import json
import sys

BASE = ("family", "name", "source", "n_rows", "n_cols", "n_vertices",
        "n_edges", "cell_area")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "docs/atlas.json"
    dst = sys.argv[2] if len(sys.argv) > 2 else "docs/atlas_features.csv"
    with open(src) as f:
        atlas = json.load(f)
    index = {"spring": atlas["metadata"]["spring_default_idx"],
             "beam": atlas["metadata"]["beam_default_idx"]}
    rows = []
    for g in atlas["grounds"]:
        row = {k: g[k] for k in BASE}
        for model, i in index.items():
            for k in ("nu_min", "nu_max", "classification"):
                row[f"{model}_{k}"] = g[model][k][i]
        for block in ("phonon", "humidity", "thermal"):
            for k, v in sorted(g[block].items()):
                row[f"{block}_{k}"] = v
        row["net_canonical"] = g["net_canonical"]
        rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows, {len(fields)} columns -> {dst}")


if __name__ == "__main__":
    main()
