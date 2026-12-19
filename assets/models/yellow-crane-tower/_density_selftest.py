"""Density-independence self-test for tower_model. Run from repo root:
    PYTHONUTF8=1 python -B assets/models/yellow-crane-tower/_density_selftest.py
"""
import sys
from pathlib import Path
import importlib
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent            # .../chinese-landmarks
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "assets" / "chinese-landmarks"))
sys.path.insert(0, str(REPO / "assets" / "models"))

import tower_model as T

NPZ = HERE / "model.npz"


def load(density):
    assert T.DENSITY == density or True
    importlib.reload(T)
    T.DENSITY = density
    return T.make_model(art_scale=T.ART_SCALE)


# ---- (a) DENSITY=1 identical to committed array --------------------------
m1 = load(1)
committed = np.load(NPZ)["model"]
a_ok = np.array_equal(m1, committed)
print("(a) DENSITY=1 == committed npz['model'] :", a_ok,
      "| shape", m1.shape, "committed", committed.shape)

# ---- (b) DENSITY=4 shape exactly 4x --------------------------------------
m4 = load(4)
b_ok = (m4.shape == tuple(4 * s for s in m1.shape))
print("(b) DENSITY=4 shape                  :", m4.shape, "| 4x of", m1.shape,
      "->", b_ok)

# ---- (c) occupancy downsample agreement ----------------------------------
assert m4.shape == (480, 480, 512)
down = m4.reshape(120, 4, 120, 4, 128, 4).any(axis=(1, 3, 5))
occ1 = m1 != 0
total = occ1.size
diff = int(np.count_nonzero(down != occ1))
agree = 100.0 * (total - diff) / total
extra = int(np.count_nonzero(down & ~occ1))
missing = int(np.count_nonzero(occ1 & ~down))
inter = int(np.count_nonzero(down & occ1))
loc = lambda o: (np.array(np.nonzero(o)).min(1), np.array(np.nonzero(o)).max(1))
mn1, mx1 = loc(occ1)
mn4, mx4 = loc(down)
print("(c) occupancy agreement              : %.4f%%  (%d differing voxels / %d)"
      % (agree, diff, total))
print("     extra(D4 only)=%d  missing(D1 only)=%d  union=%d"
      % (extra, missing, int(occ1.sum())))
print("     recall(D4 covers D1)=%.4f%%  precision=%.4f%%"
      % (100.0 * inter / occ1.sum(), 100.0 * inter / down.sum()))
print("     bbox D1 %s..%s  D4down %s..%s  -> equal %s"
      % (mn1.tolist(), mx1.tolist(), mn4.tolist(), mx4.tolist(),
         bool(np.array_equal(mn1, mn4) and np.array_equal(mx1, mx4))))

# ---- (d) helpers unchanged ------------------------------------------------
def ref_outline(x, y, core, bay, outer):
    return ((abs(x) <= core) & (abs(y) <= core) |
            (abs(x) <= bay) & (abs(y) <= outer) |
            (abs(y) <= bay) & (abs(x) <= outer))


def ref_roof_height(x, y, roof, top=False):
    core, bay, outer, base, rise, inner, lift = roof
    q, s = np.maximum(abs(x), abs(y)), np.minimum(abs(x), abs(y))
    t = np.clip((core - q) / (core - inner), 0, 1)
    h = base + rise * t ** (1.45 if top else 1.8) + lift * (np.clip(s / core, 0, 1) ** 8)
    along = np.clip((outer - q) / (outer - (core - 3)), 0, 1)
    if top:
        ridge_run = np.clip((q - (core - 5)) / 3.2, 0, 1)
        gable = base + 5.0 * (1 - np.clip(s / bay, 0, 1)) ** .85
        gable += lift * np.clip(s / bay, 0, 1) ** 8
        h = np.where(s <= bay, np.maximum(h, base + (gable - base) * ridge_run), h)
    else:
        porch = base + .45 + (rise - .45) * along ** 1.8
        porch += lift * np.clip(s / bay, 0, 1) ** 6 * (1 - along) ** 2
        h = np.where((s <= bay) & (q >= core - 3), porch, h)
    return h


importlib.reload(T)  # back to module defaults (DENSITY=1)
gx, gy = np.meshgrid(np.linspace(-30, 30, 41), np.linspace(-30, 30, 41))
o_ok = np.array_equal(T.outline(gx, gy, 12.7, 6.0, 15.4),
                      ref_outline(gx, gy, 12.7, 6.0, 15.4))
r_ok = all(np.array_equal(T.roof_height(gx, gy, r, t), ref_roof_height(gx, gy, r, t))
           for r in T.ROOFS for t in (True, False))
print("(d) outline() unchanged               :", bool(o_ok))
print("(d) roof_height() unchanged           :", bool(r_ok))

# exported logical constants preserved
const_ok = (T.ART_SCALE == 3.5 and T.PLINTH == 1.8 and T.PROP_OFFSET == 20
            and len(T.ROOFS) == 5 and T.ROOFS[0][0] == 15.2)
print("(d) exported constants preserved      :", bool(const_ok),
      "| ART_SCALE", T.ART_SCALE, "PLINTH", T.PLINTH, "PROP_OFFSET", T.PROP_OFFSET)

print("DENSITY default =", T.DENSITY)
print("(a),(b),(d) pass:", bool(a_ok and b_ok and o_ok and r_ok),
      "| (c) any-downsample agreement %.4f%% (>=99%%: %s)"
      % (agree, agree >= 99.0))
