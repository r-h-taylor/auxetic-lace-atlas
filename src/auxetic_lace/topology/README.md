# Topologies

Lists every net with four struts at each joint, then moves the joints to give the best Poisson ratio.

| File | What it does |
|---|---|
| `enumerate.c` | Lists nets with n joints per cell as maps on the torus, each once up to choice of cell, shear, rotation and mirror image. Also counts the laces each net can be worked as. |
| `match.c` | Reduces a drawn net to its primitive cell and prints a code; equal codes mean equal topology. |
| `tuner.c` | Scores a joint layout by nu in its worst direction, for thread (pins with angle springs) or printed meshes (fused struts). |
| `nets.py` | Python access to the first two, and the geometry helpers. |
| `tune.py` | Searches joint positions and cell shape for the lowest score. Needs SciPy. |
| `vibration.py` | Wave speeds and band gaps, with a unit mass at each joint. |
| `stretch.py` | Opens and closes a net at large stretch and reports the usable range. |

The C files compile on first use and need `cc`, `gcc` or `clang`.

```python
from auxetic_lace.topology import nets, tune, stretch

counts, found = nets.enumerate_nets(6)
net = [t for t in found if t.primitive][25]  # T6_026
p, L, result = tune.tune(net.code, net.shifts, tune.PRINTED)
states, start, ends = stretch.follow(nets.build_net(net.code, net.shifts), p, L)
```

Rebuild `docs/topologies.json`, `docs/topologies.csv` and `docs/overview.json` (the data for the plot on the home page) with `python3 build_topologies.py --reuse` (under a minute), or without `--reuse` to
tune again.

## What has been checked

- With loops and double edges allowed, the counts equal the exact series for 4-valent maps on the torus up to 7 joints
  (to 6 in the test suite).
- Totals over repeated cells equal the sum over primitive nets, up to 11 joints.
- Every ground in `docs/atlas.json` with up to 11 joints is in the list.
- Vibration frequencies equal those of `auxetic_lace.phonons` on the drawn grounds.
- The fused-strut model gives the textbook values for a square grid and a honeycomb.

## Limits

- Exactly four struts at every joint. That is a lace rule, not a printing one.
- Two struts between the same pair of joints in the same place are left out.
- Tuning is a search, so a better layout may exist. "Not found" for exact nu = -1 is not a proof.
- nu is for small strain. The stretch range assumes struts keep their length, and ranges below about 2.5% are not resolved.
- Band gaps come from a 16 by 16 grid of wave vectors, for motion in the plane of the mesh.
- Creep, yielding, joint fillets, contact and out-of-plane buckling are not modelled.
- That every net can be worked as lace holds for all nets listed so far; it is not proved in general.
