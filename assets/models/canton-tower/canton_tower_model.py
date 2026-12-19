"""Canton Tower: a ruled, eccentric elliptical lattice, in model units."""
import os
import numpy as np

# Match the current Pearl's measured 307 u / 468 m total-height scale.
UNITS_PER_METRE = 307 / 468
ART_SCALE = 2 * UNITS_PER_METRE
# Extrazoom discretisation: the same physical shape rendered on a grid DENSITY
# times finer in every axis. DENSITY=1 reproduces the native-rate model exactly.
DENSITY = int(os.environ.get('OPRL_DENSITY', 1))
SIZE = (120, 120, 400)
STONE, COLUMN, RING, BRACE, CORE, GLASS, DECK, RED = range(1, 9)
PROP_OFFSET = 20
BASE_AXES = (80, 72)  # Base minor axis enlarged by 20% for the model silhouette.
TOP_AXES = (50, 49)   # Top minor axis enlarged by 8.9% for the model silhouette.
TWIST = np.deg2rad(135)
ROTATION = np.array([[np.cos(TWIST), -np.sin(TWIST)],
                     [np.sin(TWIST), np.cos(TWIST)]])


def section(t, theta):
    """24 straight generators between rotated ellipses; no symmetric hourglass."""
    p = np.array([BASE_AXES[0]/2 * np.cos(theta), BASE_AXES[1]/2 * np.sin(theta)])
    q = ROTATION @ np.array([TOP_AXES[0]/2 * np.cos(theta), TOP_AXES[1]/2 * np.sin(theta)])
    # The offset is a documented visual estimate, not a surveyed dimension.
    xy = (1-t) * p + t * (q + np.array([6, -3]))
    return np.array([60 + xy[0]*UNITS_PER_METRE,
                     60 + xy[1]*UNITS_PER_METRE,
                     (3 + t*447)*UNITS_PER_METRE])


def make_model():
    # Internal metres->voxels factor; UNITS_PER_METRE/ART_SCALE stay logical 1x.
    d = DENSITY
    factor = UNITS_PER_METRE * d
    size = tuple(s*d for s in SIZE)   # grid size scales xDENSITY in every axis

    def sec(t, theta):
        """Density-scaled section; section() itself stays in logical 1x units."""
        return section(t, theta) * d

    model = np.zeros(size, np.uint8)
    model[:, :, 0:d] = STONE

    def tube(a, b, radius, material):
        a, b = np.array(a), np.array(b)
        lo = np.maximum(np.floor(np.minimum(a, b)-radius).astype(int), 0)
        hi = np.minimum(np.ceil(np.maximum(a, b)+radius).astype(int), size)
        grid = np.moveaxis(np.indices(hi-lo, dtype=float), 0, -1) + lo + .5
        direction = b-a
        t = np.clip(((grid-a)*direction).sum(axis=-1)/(direction@direction), 0, 1)
        distance = ((grid-a-t[..., None]*direction)**2).sum(axis=-1)
        target = model[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        target[distance <= radius*radius] = material

    def ellipse(cx, cy, rx, ry, z0, z1, material, angle=0):
        x, y = np.indices(size[:2], dtype=float) + .5
        dx, dy = x-cx, y-cy
        u, v = dx*np.cos(angle)+dy*np.sin(angle), -dx*np.sin(angle)+dy*np.cos(angle)
        mask = (u/rx)**2 + (v/ry)**2 <= 1
        model[:, :, z0:z1][mask] = material

    def loop(points, radius, material):
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            tube(a, b, radius, material)

    # Low entrance terrace, entirely inside the 3x3 open public-paving boundary.
    ellipse(60*d, 60*d, 34*d, 27*d, 1*d, 2*d, STONE)
    ellipse(60*d, 60*d, 31*d, 24*d, 2*d, 3*d, DECK)
    model[49*d:71*d, 28*d:36*d, 1*d:2*d] = STONE
    model[50*d:70*d, 31*d:38*d, 2*d:3*d] = STONE
    model[51*d:69*d, 34*d:40*d, 3*d:4*d] = DECK
    ellipse(60*d, 60*d, 19*d, 14*d, 3*d, 10*d, GLASS)
    ellipse(60*d, 60*d, 20*d, 15*d, 10*d, 12*d, DECK)
    model[56*d:64*d, 45*d:48*d, 3*d:9*d] = CORE
    model[53*d:67*d, 43*d:49*d, 9*d:10*d] = COLUMN

    # Vertical, dark concrete/elevator core. Its axis differs from the base ellipse.
    cx, cy = 62.5*d, 58.8*d
    ellipse(cx, cy, 8.5*factor, 7*factor,
            3*d, round(448*factor), CORE)
    # Glazed program clusters read as separate buildings inside the open cage.
    # Heights/plan setbacks are photo/section estimates, not floor-by-floor survey.
    for lower, upper, fraction in [(24, 36, .72), (104, 122, .69),
                                   (155, 173, .70), (335, 354, .75), (375, 443, .79)]:
        for z in range(round(lower*factor), round(upper*factor), d):
            t = (z/factor-3)/447
            matrix = (1-t)*np.diag(np.array(BASE_AXES)/2) + t*ROTATION@np.diag(np.array(TOP_AXES)/2)
            u, singular, _ = np.linalg.svd(matrix)
            angle = np.arctan2(u[1, 0], u[0, 0])
            material = DECK if (z-round(lower*factor)) % (6*d) == 0 else GLASS
            ellipse(60*d+6*t*factor, 60*d-3*t*factor,
                    singular[0]*factor*fraction,
                    singular[1]*factor*fraction, z, z+d, material, angle)

    # A restrained zigzag denotes the 170-330 m open-air stair beside the core.
    for i, z in enumerate(np.arange(173, 330, 7)*factor):
        x0, x1 = (cx-5*d, cx+5*d) if i % 2 == 0 else (cx+5*d, cx-5*d)
        tube([x0, cy-5.2*d, z], [x1, cy-5.2*d, z+7*factor], .5*d, RING)

    # 46 rings: closer near the waist. Their stations are a visual approximation.
    # Structural counts (46 rings, 24 columns, 16 pods, the 8-gon mast) are the
    # physical lattice, so they stay fixed; only the smooth-curve sample counts
    # (here 2001, the ring/roof polylines below) refine with DENSITY. The
    # renderer smooths "the 24 cylindrical columns" with 24 generator axes, so
    # the column count must remain 24 at every DENSITY.
    h = np.linspace(0, 1, 2001*d)
    density = 1 + .55*np.exp(-((h-.62)/.21)**2)
    cdf = np.cumsum(density)
    stations = np.interp(np.linspace(cdf[0], cdf[-1], 46), cdf, h)
    angles = np.arange(24)*2*np.pi/24
    # Alternate 12 of the 24 secondary braces per tier at native 1x. All primary
    # columns/rings remain; this avoids a white, visually solid mesh at the waist.
    for row, (lower, upper) in enumerate(zip(stations[:-1], stations[1:])):
        for theta in angles[row % 2::2]:
            tube(sec(lower, theta), sec(upper, theta+2*np.pi/24), .52*d, BRACE)
    for t in stations:
        loop(np.array([sec(t, a) for a in np.linspace(0, 2*np.pi, 100*d, endpoint=False)]),
             .57*d, RING)
    for theta in angles:
        # Two diameter zones are an intentional raster simplification of tapering tubes.
        tube(sec(0, theta), sec(.62, theta), .78*d, COLUMN)
        tube(sec(.62, theta), sec(1, theta), .65*d, COLUMN)

    # Original sloping roof rim and small static pods, on the widened ellipse.
    roof = np.array([sec(1, a) for a in np.linspace(0, 2*np.pi, 120*d, endpoint=False)])
    roof[:, 2] += (roof[:, 0]-cx)*.18
    loop(roof, .7*d, COLUMN)
    for theta in np.arange(16)*2*np.pi/16:
        p = sec(1, theta)
        p[2] += (p[0]-cx)*.18 + 1.2*d
        ellipse(p[0], p[1], 1.2*d, 1.2*d, round(p[2])-1*d, round(p[2])+1*d, GLASS)
        tube(p+[0, 0, .6*d], p+[0, 0, 1.3*d], .9*d, COLUMN)
    ellipse(cx, cy, 6.2*d, 5.5*d, round(450*factor)-1*d,
            round(450*factor)+1*d, DECK)

    # Octagonal lattice mast from roof to 520 m, then slim red/white antenna.
    mast_bottom, mast_top = 450*factor, 520*factor
    for theta in np.arange(8)*np.pi/4:
        a = [cx+4.6*d*np.cos(theta), cy+4.6*d*np.sin(theta), mast_bottom]
        b = [cx+2.0*d*np.cos(theta), cy+2.0*d*np.sin(theta), mast_top]
        tube(a, b, .62*d, COLUMN)
    for z in np.arange(mast_bottom, mast_top, 5*d):
        r = 4.6*d-2.6*d*(z-mast_bottom)/(mast_top-mast_bottom)
        loop(np.array([[cx+r*np.cos(a), cy+r*np.sin(a), z]
                       for a in np.arange(8)*np.pi/4]), .52*d, RING)
    ellipse(cx, cy, 6.8*d, 6*d, round(488*factor)-1*d,
            round(488*factor)+1*d, DECK)
    # Twin drop-tower tracks: static, only the characteristic vertical rails.
    for dx in (-2.8*d, 2.8*d):
        tube([cx+dx, cy-4*d, 455*factor],
             [cx+dx, cy-4*d, 485*factor], .6*d, COLUMN)
    for z in range(round(mast_top), 394*d, d):
        radius = 1.55*d if z < 356*d else (.95*d if z < 378*d else .65*d)
        material = RED if ((z-round(mast_top))//(6*d)) % 2 == 0 else COLUMN
        ellipse(cx, cy, radius, radius, z, z+d, material)
    # Explicit last pixel-column fixes the model top at 394 units.
    model[62*d, 58*d, 378*d:394*d] = COLUMN

    # Reuse the public 5-unit adults, unchanged in scale.
    from export_plaza import make_model as public_model
    people = public_model('walkers')
    # Props are authored at 40 voxels/tile, so upsample the pasted prop xDENSITY.
    people = np.repeat(np.repeat(np.repeat(people, d, 0), d, 1), d, 2)
    target = model[73*d:113*d, 16*d:56*d, :24*d]
    occupied = people != 0
    target[occupied] = people[occupied] + PROP_OFFSET
    return model
