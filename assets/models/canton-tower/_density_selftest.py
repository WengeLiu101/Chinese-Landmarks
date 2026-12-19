"""Density-independence self-test for canton_tower_model. Run from repo root:
    PYTHONUTF8=1 python -B assets/models/canton-tower/_density_selftest.py
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent            # .../chinese-landmarks
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "assets" / "chinese-landmarks"))
sys.path.insert(0, str(REPO / "assets" / "models"))

import canton_tower_model as T

NPZ = HERE / "model.npz"


def build(density):
    T.DENSITY = density
    return T.make_model()


# ---- (a) DENSITY=1 identical to committed array --------------------------
m1 = build(1)
committed = np.load(NPZ)["model"]
a_ok = np.array_equal(m1, committed)
print("(a) DENSITY=1 == committed npz['model'] :", a_ok,
      "| shape", m1.shape, "committed", committed.shape)
if not a_ok:
    diff = np.argwhere(m1 != committed)
    print("     first diffs:", diff[:5].tolist(), "count", len(diff))

# ---- (b) DENSITY=4 shape exactly 4x --------------------------------------
m4 = build(4)
b_ok = (m4.shape == tuple(4 * s for s in m1.shape))
print("(b) DENSITY=4 shape                  :", m4.shape, "| 4x of", m1.shape,
      "->", b_ok)

# ---- (c) occupancy downsample agreement ----------------------------------
occ1 = m1 != 0
total = occ1.size
if m4.shape == tuple(4 * s for s in m1.shape):
    down = m4.reshape(m1.shape[0], 4, m1.shape[1], 4, m1.shape[2], 4).any(axis=(1, 3, 5))
    diff = int(np.count_nonzero(down != occ1))
    agree = 100.0 * (total - diff) / total
    print("(c) occupancy agreement              : %.4f%%  (%d differing voxels / %d)"
          % (agree, diff, total))
    print("     down(m4) occupied=%d  occ1=%d" % (int(down.sum()), int(occ1.sum())))
else:
    agree, diff = float("nan"), -1
    print("(c) skipped: shape mismatch")

# ---- (d) section() unchanged ---------------------------------------------
BASE_AXES, TOP_AXES, UPM = T.BASE_AXES, T.TOP_AXES, T.UNITS_PER_METRE
ROTATION = T.ROTATION


def ref_section(t, theta):
    p = np.array([BASE_AXES[0]/2 * np.cos(theta), BASE_AXES[1]/2 * np.sin(theta)])
    q = ROTATION @ np.array([TOP_AXES[0]/2 * np.cos(theta), TOP_AXES[1]/2 * np.sin(theta)])
    xy = (1-t) * p + t * (q + np.array([6, -3]))
    return np.array([60 + xy[0]*UPM, 60 + xy[1]*UPM, (3 + t*447)*UPM])


thetas = np.arange(64) * 2 * np.pi / 64
d_ok = (all(np.array_equal(T.section(0, th), ref_section(0, th)) for th in thetas)
        and all(np.array_equal(T.section(1, th), ref_section(1, th)) for th in thetas))
print("(d) section(0/1, theta) unchanged     :", bool(d_ok))

# exported logical constants preserved (renderer contract)
const_ok = (T.UNITS_PER_METRE == 307 / 468 and T.ART_SCALE == 2 * (307 / 468)
            and T.PROP_OFFSET == 20 and T.SIZE == (120, 120, 400)
            and (T.STONE, T.COLUMN, T.RING, T.BRACE, T.CORE, T.GLASS, T.DECK, T.RED)
            == (1, 2, 3, 4, 5, 6, 7, 8))
print("(d) exported constants preserved      :", bool(const_ok),
      "| UNITS_PER_METRE", T.UNITS_PER_METRE, "ART_SCALE", T.ART_SCALE)
# module default restored
T.DENSITY = 1
print("DENSITY default =", T.DENSITY)
print("ALL:", bool(a_ok and b_ok and d_ok and const_ok
                 and (agree >= 99.0 if agree == agree else False)))
