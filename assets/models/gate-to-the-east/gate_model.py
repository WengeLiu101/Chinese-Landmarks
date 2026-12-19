"""Built Gate to the East: photo-estimated envelope, documented metric anchors."""
import os
import numpy as np
from export_plaza import make_model as make_prop

# Extrazoom discretisation: the same physical shape sampled on a grid DENSITY
# times finer in every axis. DENSITY=1 reproduces the native-rate model exactly.
# SIZE stays in logical (native-rate) units; the array is scaled inside
# make_model so the density can be set after import.
DENSITY = int(os.environ.get('OPRL_DENSITY', 1))
SIZE = (160, 120, 244)
BODY_ENLARGEMENT = 1.2
UNITS_PER_METRE = 307 / 468 * BODY_ENLARGEMENT
ART_SCALE = 2 * UNITS_PER_METRE
CENTER = (80., 60.)
YAW = np.deg2rad(-20)
HALF_WIDTH = 180 * UNITS_PER_METRE / 2
HALF_DEPTH = 45 * UNITS_PER_METRE / 2
ARCH_HEIGHT = 230 * UNITS_PER_METRE
ARCH_HALF_SPAN = 60 * UNITS_PER_METRE / 2
ROOF = 281 * UNITS_PER_METRE
TIP = 301.8 * UNITS_PER_METRE
PAVING, GLASS, SPANDREL, METAL, PODIUM, ENTRY = 1, 2, 3, 4, 5, 6
PROP_OFFSET = 20


def envelope(z):
    """Front/back glazing rolls into a narrow roof; not a constant-depth arch."""
    roll = 18 * BODY_ENLARGEMENT
    t = np.clip((z - (ROOF - roll)) / roll, 0, 1)
    depth = HALF_DEPTH * np.sqrt(1 - .86 * t*t)
    width = HALF_WIDTH - .9 * BODY_ENLARGEMENT * (z / ROOF)**3
    return width, depth


def opening(z):
    t = np.clip(z / ARCH_HEIGHT, 0, 1)
    return ARCH_HALF_SPAN * np.sqrt(1 - t*t)


def make_model():
    # All shape maths below runs in logical (native-rate) units; only grid sizes
    # and voxel indices scale with the density. u is the logical z of a voxel.
    d = DENSITY
    size = (SIZE[0]*d, SIZE[1]*d, SIZE[2]*d)
    a = np.zeros(size, np.uint8)
    a[:, :, 0] = PAVING
    x, y = np.indices(size[:2], dtype=float) + .5
    ux, uy = x/d, y/d
    dx, dy = abs(ux-CENTER[0]), abs(uy-CENTER[1])
    for z in range(1, int(np.ceil(ROOF*d))):
        u = (z+.5)/d
        width, depth = envelope(u)
        # Rounded corners are small; long elevations retain their broad faces.
        radius = 3 * BODY_ENLARGEMENT
        corner = np.maximum(dx-(width-radius), 0)**2 + np.maximum(dy-(depth-radius), 0)**2
        body = (dx < width) & (dy < depth) & (corner <= radius**2)
        body &= (u >= ARCH_HEIGHT) | (dx >= opening(u))
        a[:, :, z][body] = GLASS
        band = dx < BODY_ENLARGEMENT * (27 - 19 * u/ROOF)
        a[:, :, z][body & band] = SPANDREL
    # Roof coping, two rooftop plant strips and the two actual needle accents.
    roof = int(round(ROOF*d))
    for lo,hi in ((23,70),(90,137)):
        lo,hi = [round((CENTER[0]+(p-CENTER[0])*BODY_ENLARGEMENT)*d) for p in (lo,hi)]
        a[lo:hi,58*d:62*d,roof:roof+2*d] = METAL
    for position in (23,136):
        px = round((CENTER[0]+(position-CENTER[0])*BODY_ENLARGEMENT)*d)
        a[px:px+d,59*d:60*d,roof+d:int(round(TIP*d))] = METAL
    # Close-fitting U podium, open on the lake side. No surrounding mall roof.
    podium = ((ux>=8)&(ux<152)&(uy>=31)&(uy<91) & ((dx>=26)|(uy>=80)))
    for z in range(1, 20*d):
        a[:, :, z][podium & (a[:, :, z]==0)] = PODIUM
    for z in range(19*d, 20*d):
        a[:, :, z][podium] = METAL
    # Dark glazed entry bays and low canopies at each side of the east opening.
    for lo, hi in ((27,43),(117,133)):
        a[lo*d:hi*d,31*d:33*d,2*d:8*d] = ENTRY
        a[(lo-2)*d:(hi+2)*d,26*d:34*d,8*d:9*d] = METAL
    # Public-size adults: unchanged five-unit geometry, sparse entrance activity.
    source = make_prop('walkers')
    people = (source[10:13,12:14,1:6],source[10:13,19:21,1:6],source[26:29,26:29,1:6])
    for i,(px,py) in enumerate(((41,14),(46,16),(115,15),(80,34),(83,37),(25,104))):
        p = np.repeat(np.repeat(np.repeat(people[i%3],d,0),d,1),d,2)
        target = a[px*d:px*d+p.shape[0],py*d:py*d+p.shape[1],d:d+p.shape[2]]
        target[p!=0] = p[p!=0]+PROP_OFFSET
    # Turn the whole assembly, preserving proportions. The regular game camera
    # now shows a frontal opening in v0/v2 and a credible narrow side in v1/v3.
    cx,cy = CENTER[0]*d,CENTER[1]*d
    lx = (x-cx)*np.cos(YAW)+(y-cy)*np.sin(YAW)+cx
    ly = -(x-cx)*np.sin(YAW)+(y-cy)*np.cos(YAW)+cy
    ix,iy = np.floor(lx).astype(int),np.floor(ly).astype(int)
    valid = (ix>=0)&(ix<size[0])&(iy>=0)&(iy<size[1])
    turned = np.zeros_like(a)
    turned[valid] = a[ix[valid],iy[valid]]
    turned[:,:,0] = PAVING
    return turned
