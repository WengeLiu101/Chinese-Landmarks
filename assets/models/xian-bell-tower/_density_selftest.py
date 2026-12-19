"""Density self-test for xian_bell_tower_model.

Run from the repo root:
    PYTHONUTF8=1 python -B assets/models/xian-bell-tower/_density_selftest.py
"""
import sys, types, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'assets' / 'chinese-landmarks'))

SRC_PATH = HERE / 'xian_bell_tower_model.py'
SOURCE = SRC_PATH.read_text(encoding='utf-8')


def load(density):
    """Exec the module source with DENSITY overridden (import-time constant)."""
    src = SOURCE.replace('DENSITY = 1', 'DENSITY = %d' % density, 1)
    mod = types.ModuleType('xbt_%d' % density)
    mod.__file__ = str(SRC_PATH)
    exec(compile(src, str(SRC_PATH), 'exec'), mod.__dict__)
    return mod


def roof_height_ref(x, y, roof):
    """Independent copy of the pre-change roof_height (must stay untouched)."""
    outer, inner, base, rise, lift = roof
    radius = np.maximum(abs(x), abs(y))
    t = np.clip((outer - radius) / (outer - inner), 0, 1)
    corner = (np.minimum(abs(x), abs(y)) / outer) ** 8
    return base + rise * t ** 1.65 + lift * corner


m1 = load(1)
m4 = load(4)

print('m1.DENSITY =', m1.DENSITY, ' SIZE,HEIGHT =', (m1.SIZE, m1.HEIGHT),
      ' UNITS_PER_METRE =', m1.UNITS_PER_METRE, ' ART_SCALE =', m1.ART_SCALE)
print('m4.DENSITY =', m4.DENSITY, ' SIZE,HEIGHT =', (m4.SIZE, m4.HEIGHT),
      ' UNITS_PER_METRE =', m4.UNITS_PER_METRE, ' ART_SCALE =', m4.ART_SCALE)

a1 = m1.make_building()
a4 = m4.make_building()

# (a) DENSITY=1 identical to committed array.
committed = np.load(HERE / 'model.npz')['model']
ident = np.array_equal(a1, committed)
print('\n(a) DENSITY=1 array_equal(committed model.npz) :', ident)

# (b) DENSITY=4 shape is 4x in every axis.
print('(b) shape D1 =', a1.shape, ' shape D4 =', a4.shape,
      ' exact 4x each axis:', a4.shape == tuple(4 * s for s in a1.shape))

# (c) downsample occupancy of D4 by 4x4x4 any(), compare to D1 occupancy.
d, hh, w = a1.shape
down = (a4.reshape(d, 4, hh, 4, w, 4) != 0).any(axis=(1, 3, 5))
occ1 = a1 != 0
diff = int(np.count_nonzero(down != occ1))
total = int(occ1.size)
agree = 100.0 * (1.0 - diff / total)
print('(c) differing voxels = %d / %d  -> agreement = %.6f%%' % (diff, total, agree))
print('    occupied D1 = %d  occupied downsample = %d  AND-mismatch = %d'
      % (int(occ1.sum()), int(down.sum()), int(np.count_nonzero(down & ~occ1))))

# (d) roof_height identical to independent pre-change formula.
rng = np.random.default_rng(12345)
gx = rng.uniform(-25, 25, 4000)
gy = rng.uniform(-25, 25, 4000)
# plus an exact grid of inputs
gxg, gyg = np.meshgrid(np.linspace(-25, 25, 41), np.linspace(-25, 25, 41))
gx = np.concatenate([gx, gxg.ravel()])
gy = np.concatenate([gy, gyg.ravel()])
rh_ok = True
for roof in m1.ROOFS:
    got1 = m1.roof_height(gx, gy, roof)
    got4 = m4.roof_height(gx, gy, roof)
    exp = roof_height_ref(gx, gy, roof)
    rh_ok &= bool(np.array_equal(got1, exp)) and bool(np.array_equal(got4, exp))
print('(d) roof_height identical to pre-change values on %d inputs :' % gx.size, rh_ok)

print('\nFINAL DENSITY=4 array shape:', a4.shape, a4.dtype)
