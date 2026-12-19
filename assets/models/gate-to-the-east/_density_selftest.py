"""Density-independence self-test for gate_model. Run from repo root:
    PYTHONUTF8=1 python -B assets/models/gate-to-the-east/_density_selftest.py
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

import gate_model as G

NPZ = HERE / "model.npz"


def build(density):
    importlib.reload(G)
    G.DENSITY = density
    return G.make_model()


# ---- (a) DENSITY=1 identical to committed array --------------------------
m1 = build(1)
committed = np.load(NPZ)["model"]
a_ok = np.array_equal(m1, committed)
print("(a) DENSITY=1 == committed npz['model'] :", a_ok,
      "| shape", m1.shape, "committed", committed.shape)

# ---- (b) DENSITY=4 shape exactly 4x --------------------------------------
m4 = build(4)
b_ok = (m4.shape == tuple(4 * s for s in m1.shape))
print("(b) DENSITY=4 shape                  :", m4.shape, "| 4x of", m1.shape,
      "->", b_ok)

# ---- (c) occupancy downsample agreement ----------------------------------
assert m4.shape == tuple(4 * s for s in m1.shape)
sx, sy, sz = m1.shape
down = m4.reshape(sx, 4, sy, 4, sz, 4).any(axis=(1, 3, 5))
occ1 = m1 != 0
total = occ1.size
diff = int(np.count_nonzero(down != occ1))
agree = 100.0 * (total - diff) / total
print("(c) occupancy agreement              : %.4f%%  (%d differing voxels / %d)"
      % (agree, diff, total))
print("     downsum(m4)=%d  occ1=%d   false-neg=%d  false-pos=%d"
      % (int(down.sum()), int(occ1.sum()), int((occ1 & ~down).sum()),
         int((down & ~occ1).sum())))

# ---- (d) helpers + exported constants unchanged --------------------------
# Reference formulas transcribed verbatim from the original module: envelope()
# and opening() must still evaluate to these values at any DENSITY.
def ref_envelope(z):
    roll = 18 * G.BODY_ENLARGEMENT
    t = np.clip((z - (G.ROOF - roll)) / roll, 0, 1)
    return G.HALF_WIDTH - .9 * G.BODY_ENLARGEMENT * (z / G.ROOF)**3, \
        G.HALF_DEPTH * np.sqrt(1 - .86 * t * t)


def ref_opening(z):
    t = np.clip(z / G.ARCH_HEIGHT, 0, 1)
    return G.ARCH_HALF_SPAN * np.sqrt(1 - t * t)


zs = np.linspace(-50.0, 350.0, 801)

importlib.reload(G)                      # module defaults (DENSITY=1)
e1 = G.envelope(zs)
o1 = G.opening(zs)
ref_e1 = ref_envelope(zs)
ref_o1 = ref_opening(zs)
d1_ok = bool(np.array_equal(e1[0], ref_e1[0]) and np.array_equal(e1[1], ref_e1[1])
             and np.array_equal(o1, ref_o1))

G.DENSITY = 4                            # helpers must ignore density
e4 = G.envelope(zs)
o4 = G.opening(zs)
d4_ok = bool(np.array_equal(e1[0], e4[0]) and np.array_equal(e1[1], e4[1])
             and np.array_equal(o1, o4))

print("(d) envelope()/opening() == reference (DENSITY=1):", d1_ok)
print("(d) envelope()/opening() identical at DENSITY=4 :", d4_ok)

importlib.reload(G)
const_ok = (G.CENTER == (80., 60.) and np.isclose(G.YAW, np.deg2rad(-20))
            and np.isclose(G.ROOF, 281 * G.UNITS_PER_METRE)
            and np.isclose(G.ARCH_HEIGHT, 230 * G.UNITS_PER_METRE)
            and np.isclose(G.HALF_DEPTH, 45 * G.UNITS_PER_METRE / 2)
            and G.BODY_ENLARGEMENT == 1.2 and G.PROP_OFFSET == 20
            and (G.PAVING, G.GLASS, G.SPANDREL, G.METAL, G.PODIUM, G.ENTRY)
                == (1, 2, 3, 4, 5, 6))
print("(d) exported constants preserved                :", bool(const_ok),
      "| DENSITY", G.DENSITY)

print("ALL:", bool(a_ok and b_ok and agree >= 99.0 and d1_ok and d4_ok and const_ok))
