"""东方明珠 4x 重建：圆盘层按旋转体解析重建，其余层（三条腿/底座）用三线性升采样。

实测结构（1x 80×80×312）
------------------------
- z=0        方形地台
- z≈5-45     6 根柱子（内圈 3 根 r≈7.5、外圈 3 根 r≈29，各差 120°）
- z≈45-90    下球（单体圆盘，r 最大 18）
- z≈90-160   3 根内柱 + 中心细杆
- z≈160-200  上球（单体圆盘，r 最大 15.5）
- z≈200-260  中心细杆；z>260 天线尖

只有球和中心杆是绕轴旋转体；柱子是分离的小圆，按层判定后交给三线性升采样，
避免把 6 根柱子按角度取众数抹成圆环。
"""
import numpy as np
from scipy import ndimage


def _resample3_occ(volume, k, chunk=64):
    """三线性放大占据场 + 0.5 阈值，沿 z 分块，避免 4x 全尺寸 float32 数组。

    canton 这类 480×480×1600 的模型，一次性 float32 要 1.4GB（2026-11-21 实测撑爆 16GB 机器）。
    """
    src = volume != 0
    X, Y, Z = src.shape
    out = np.empty((X * k, Y * k, Z * k), bool)

    def axis(n):
        i = (np.arange(n * k) + .5) / k - .5
        i0 = np.floor(i).astype(int)
        i1 = i0 + 1
        t = (i - i0).astype(np.float32)
        return np.clip(i0, 0, n - 1), np.clip(i1, 0, n - 1), t

    x0, x1, tx = axis(X)
    y0, y1, ty = axis(Y)
    z0, z1, tz = axis(Z)
    for s in range(0, Z * k, chunk):
        e = min(s + chunk, Z * k)
        A = src[:, :, z0[s:e]].astype(np.float32) * (1 - tz[s:e]) + src[:, :, z1[s:e]] * tz[s:e]
        B = A[:, y0, :] * (1 - ty)[None, :, None] + A[:, y1, :] * ty[None, :, None]
        C = B[x0, :, :] * (1 - tx)[:, None, None] + B[x1, :, :] * tx[:, None, None]
        out[:, :, s:e] = C > .5
        del A, B, C
    return out


def _nearest_material(base, d):
    """按 1x 网格取最近材料再放大，而不是在放大网格上做 max 填充。

    grey_dilation 取的是**最大值**，材料号大的（白 m11、黄 m3）会沿表面
    扩散若干体素，4x/5x 下表现为灰带上的白麻点、黄瓦上的黑点。
    1x 网格只有几百万体素，EDT 只要 ~100MB，不存在内存问题。
    """
    from scipy import ndimage
    occ = base != 0
    if occ.all():
        nearest = base
    else:
        idx = ndimage.distance_transform_edt(~occ, return_distances=False, return_indices=True)
        nearest = base[tuple(idx)]
    out = nearest
    for axis in (0, 1, 2):
        out = np.repeat(out, d, axis)
    return out

def _dilate_fill(volume, iters=6, chunk=32):
    """用邻域非零材料补 0 体素；沿 z 分块，临时数组只有 chunk 那么厚。"""
    from scipy import ndimage
    out = volume.copy()
    Z = out.shape[2]
    for _ in range(iters):
        if not (out == 0).any():
            break
        nxt = out.copy()
        for s in range(0, Z, chunk):
            e = min(s + chunk, Z)
            a, b = max(0, s - 1), min(Z, e + 1)
            grown = ndimage.grey_dilation(out[:, :, a:b], size=3, mode='constant', cval=0)
            win = grown[:, :, s - a:e - a]
            seg = out[:, :, s:e]
            nxt[:, :, s:e] = np.where((seg == 0) & (win != 0), win, seg)
            del grown, win, seg
        out = nxt
    return out


def _resample2d(a, k):
    h, w = a.shape
    zi = (np.arange(h * k) + .5) / k - .5
    ri = (np.arange(w * k) + .5) / k - .5
    z0 = np.floor(zi).astype(int); z1 = z0 + 1; tz = zi - z0
    r0 = np.floor(ri).astype(int); r1 = r0 + 1; tr = ri - r0
    z0c = np.clip(z0, 0, h - 1); z1c = np.clip(z1, 0, h - 1)
    r0c = np.clip(r0, 0, w - 1); r1c = np.clip(r1, 0, w - 1)
    tmp = a[z0c] * (1 - tz)[:, None] + a[z1c] * tz[:, None]
    return tmp[:, r0c] * (1 - tr) + tmp[:, r1c] * tr


def _resample3(a, k):
    a = a.astype(np.float32)
    def axis(n):
        i = (np.arange(n * k) + .5) / k - .5
        i0 = np.floor(i).astype(int); i1 = i0 + 1
        t = (i - i0).astype(np.float32)
        return np.clip(i0, 0, n - 1), np.clip(i1, 0, n - 1), t
    z0, z1, tz = axis(a.shape[2]); y0, y1, ty = axis(a.shape[1]); x0, x1, tx = axis(a.shape[0])
    A = a[:, :, z0] * (1 - tz) + a[:, :, z1] * tz
    B = A[:, y0, :] * (1 - ty)[None, :, None] + A[:, y1, :] * ty[None, :, None]
    return B[x0, :, :] * (1 - tx)[:, None, None] + B[x1, :, :] * tx[:, None, None]


def _round_layers(model, center, tol=2.5, fill=0.72):
    """返回每一层是否"以轴为中心的圆盘"。"""
    cx, cy = center
    flags = np.zeros(model.shape[2], bool)
    for z in range(model.shape[2]):
        sl = model[:, :, z] > 0
        if not sl.any():
            continue
        lab, n = ndimage.label(sl, structure=np.ones((3, 3)))
        if n != 1:
            continue                      # 多块（腿 + 中心杆）不算旋转体层
        ys, xs = np.nonzero(sl)
        if abs(xs.mean() + .5 - cx) > tol or abs(ys.mean() + .5 - cy) > tol:
            continue
        rmax = np.hypot(xs + .5 - cx, ys + .5 - cy).max()
        if rmax < 3:
            continue
        if len(xs) / (np.pi * rmax ** 2) < fill:
            continue
        flags[z] = True
    # 去掉孤立单层，避免在球体边缘来回切换
    for z in range(1, len(flags) - 1):
        if flags[z] and not (flags[z - 1] or flags[z + 1]):
            flags[z] = False
    return flags


def _profile(model, center, radius_limit, zrange):
    cx, cy = center
    angles = np.deg2rad(np.arange(0, 360, 2.0))
    rr = np.arange(radius_limit) + .5
    xs = np.floor(cx + np.outer(rr, np.cos(angles))).astype(int)
    ys = np.floor(cy + np.outer(rr, np.sin(angles))).astype(int)
    nx, ny = model.shape[:2]
    inside = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny)
    xs_c = np.clip(xs, 0, nx - 1); ys_c = np.clip(ys, 0, ny - 1)
    prof = np.zeros((len(zrange), radius_limit), model.dtype)
    for i, z in enumerate(zrange):
        vals = model[xs_c, ys_c, z] * inside
        for k in range(radius_limit):
            prof[i, k] = np.bincount(vals[k]).argmax()
    return prof


def _trilinear(volume, k):
    occ = _resample3_occ(volume, k)
    mat = _nearest_material(volume, k)
    return np.where(occ, mat, 0).astype(volume.dtype)


def rebuild(inputs, density):
    return {key: _rebuild_one(value, density) for key, value in inputs.items()}


# 东方明珠圆形底座（模型体素单位，中心与球体同轴 40.65）：
#   (z_start, z_end, 半径, 默认材料)
#   下层圆台 z1..3 r≈24、上层蓝灰圆台 z4..8 r≈22、顶层压顶 z9 r≈23
PEARL_BASE_TIERS = (
    (1.0, 4.0, 24.20, 1),
    (4.0, 9.0, 22.60, 3),
    (9.0, 10.0, 23.20, 6),
)


def _stamp_base(out, base, d):
    """用解析圆柱重塑东方明珠的圆形底座台阶；3 条斜腿/连桥保留原几何。"""
    nxf, nyf, nzf = out.shape
    cx = cy = 40.65
    xs = (np.arange(nxf) + .5) / d
    ys = (np.arange(nyf) + .5) / d
    rad = np.hypot(xs[None, :] - cx, ys[:, None] - cy)
    xb = np.clip((np.arange(nxf) // d), 0, base.shape[0] - 1)
    yb = np.clip((np.arange(nyf) // d), 0, base.shape[1] - 1)
    for z0, z1, R, default_mat in PEARL_BASE_TIERS:
        inside = rad <= R
        zf0 = max(0, int(np.floor(z0 * d)))
        zf1 = min(nzf, int(np.ceil(z1 * d)))
        for zf in range(zf0, zf1):
            zlog = (zf + .5) / d
            if zlog < z0 or zlog >= z1:
                continue
            pz = min(zf // d, base.shape[2] - 1)
            orig = base[np.ix_(xb, yb, [pz])][:, :, 0]
            m = np.where(orig != 0, orig, default_mat).astype(np.uint8)
            sl = out[:, :, zf]
            sl[inside] = m[inside]


# 东方明珠三条斜撑（模型逻辑坐标）：从底座外 3 个脚座斜向汇入下球下方
# 的三根立柱。端点和 renderer.py 的解析圆柱/半径完全一致。
#   (foot_x, foot_y), (top_x, top_y)
PEARL_STRUTS = (
    ((40.65, 73.15), (40.65, 48.45)),
    ((12.05, 25.05), (34.15, 36.75)),
    ((69.25, 25.05), (47.15, 36.75)),
)
PEARL_STRUT_Z = (4.55, 48.75)
PEARL_STRUT_RADIUS = 2.10          # 斜撑圆柱半径（模型体素单位）
PEARL_STRUT_JOINT_T = 0.519        # 中段小球节点在轴上的比例
PEARL_STRUT_JOINT_RADIUS = 3.60    # 中段深色节点球半径


def _stamp_struts(out, base, d):
    """在 d 密网格上把 3 条阶梯状体素斜撑重建成解析圆柱 + 中段小球。

    原模型斜撑是 1x 对角楼梯体素，4x 放大后边缘呈明显阶梯锯齿，且中部
    深色节点 (m6) 是 8×8×8 方块。这里用 3D 圆柱距离方程重建平滑斜撑
    (m1) 和解析小球节点 (m6)，并清掉旧的体素壳层耳朵。
    """
    nxf, nyf, nzf = out.shape
    xs = (np.arange(nxf) + .5) / d
    ys = (np.arange(nyf) + .5) / d
    zs = (np.arange(nzf) + .5) / d
    R = PEARL_STRUT_RADIUS
    z0, z1 = PEARL_STRUT_Z
    for (foot, top) in PEARL_STRUTS:
        p0 = np.array([foot[0], foot[1], z0], float)
        p1 = np.array([top[0], top[1], z1], float)
        axis = p1 - p0
        L = float(np.linalg.norm(axis))
        u = axis / L
        uz = u[2]
        zsel = np.where((zs >= z0 - 2.0) & (zs <= z1 + 1.5))[0]
        for iz in zsel:
            z = zs[iz]
            # 该 z 高度斜撑中心线在 xy 平面的位置
            cxy = p0[:2] + u[:2] * (z - p0[2]) / uz
            # 需要清理/重建的 xy 范围：旧体素壳最远约 4.6 体素
            reach = 5.2
            ix0 = max(0, int(np.floor((cxy[0] - reach) * d)))
            ix1 = min(nxf, int(np.ceil((cxy[0] + reach) * d)))
            iy0 = max(0, int(np.floor((cxy[1] - reach) * d)))
            iy1 = min(nyf, int(np.ceil((cxy[1] + reach) * d)))
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            X, Y = np.meshgrid(xs[ix0:ix1], ys[iy0:iy1], indexing='ij')
            dx = X - p0[0]
            dy = Y - p0[1]
            dz = z - p0[2]
            t = dx * u[0] + dy * u[1] + dz * u[2]
            px = dx - t * u[0]
            py = dy - t * u[1]
            pz = dz - t * u[2]
            dist = np.sqrt(px * px + py * py + pz * pz)
            sl = out[ix0:ix1, iy0:iy1, iz]
            # 清掉旧对角体素壳（m1）与旧方块节点（m6）；节点段清得稍宽
            near_joint = 21.0 <= z <= 33.5
            clear_r = 4.6 if near_joint else 3.45
            clear = (dist <= clear_r) & ((sl == 1) | (sl == 6))
            sl[clear] = 0
            body = (dist <= R) & (t >= -0.5) & (t <= L + 0.5)
            sl[body] = 1
            out[ix0:ix1, iy0:iy1, iz] = sl
        # 中段节点小球（m6）
        jc = p0 + PEARL_STRUT_JOINT_T * axis
        Rj = PEARL_STRUT_JOINT_RADIUS
        zsel = np.where((zs >= jc[2] - Rj - 0.2) & (zs <= jc[2] + Rj + 0.2))[0]
        for iz in zsel:
            z = zs[iz]
            dx0 = np.sqrt(max(0.0, Rj * Rj - (z - jc[2]) ** 2))
            ix0 = max(0, int(np.floor((jc[0] - dx0 - 0.2) * d)))
            ix1 = min(nxf, int(np.ceil((jc[0] + dx0 + 0.2) * d)))
            iy0 = max(0, int(np.floor((jc[1] - dx0 - 0.2) * d)))
            iy1 = min(nyf, int(np.ceil((jc[1] + dx0 + 0.2) * d)))
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            X, Y = np.meshgrid(xs[ix0:ix1], ys[iy0:iy1], indexing='ij')
            sph = (X - jc[0]) ** 2 + (Y - jc[1]) ** 2 + (z - jc[2]) ** 2 <= Rj * Rj
            sl = out[ix0:ix1, iy0:iy1, iz]
            sl[sph] = 6
            out[ix0:ix1, iy0:iy1, iz] = sl


def _rebuild_one(base, density):
    d = int(density)
    out = _trilinear(base, d)
    _stamp_base(out, base, d)
    _stamp_struts(out, base, d)
    _stamp_pearls(out, base, d)
    return out.astype(base.dtype)


# 三颗球的解析参数（逻辑模型坐标，模型体素单位）。
# 与 renderer.py 中 geometry.json 的球心定义严格一致：
#   renderer 用 shape_x=(point_x-40)/1.3+80，shape_z=point_z/1.3，
#   并在球心坐标上 +0.5；反算回模型坐标即下面的中心。
# 半径取 geometry 的 r/rz*1.3 略加 0.3~0.8 体素，完整包住原始体素壳层。
PEARL_SPHERES = (
    # cx,   cy,   cz,    r,    rz    (lower ball: geometry r13 rz15)
    (40.65, 40.65, 64.35, 17.20, 19.50),
    # upper ball: geometry r11 rz13; 中心/半高按原始 z 范围 162..196 校准
    (40.65, 40.65, 180.05, 14.90, 17.80),
    # space capsule: geometry r4 rz5
    (40.65, 40.65, 225.55, 5.40, 6.60),
)


def _sphere_layer_materials(base, cx, cy, cz, r, rz):
    """各 z 层球内的主材料（保留原模型的材质色带顺序，不保留体素块）。"""
    nx, ny, nz = base.shape
    ys, xs = np.mgrid[0:ny, 0:nx]
    xc, yc = xs + .5, ys + .5
    mats = {}
    z0 = max(0, int(np.floor(cz - rz)))
    z1 = min(nz - 1, int(np.ceil(cz + rz)))
    for zb in range(z0, z1 + 1):
        dz = (zb + .5 - cz) / rz
        if abs(dz) >= 1:
            continue
        rr = r * float(np.sqrt(max(0.0, 1.0 - dz * dz)))
        sl = base[:, :, zb]
        ring = (sl > 0) & ((xc - cx) ** 2 + (yc - cy) ** 2 <= (rr + 1.6) ** 2)
        vals = sl[ring]
        if vals.size:
            mats[zb] = int(np.bincount(vals).argmax())
    return mats


def _stamp_pearls(out, base, d):
    """在密网格上用解析椭球重建三颗球，替换原来的 1x 剖面旋转体。"""
    nxf, nyf, nzf = out.shape
    xs = (np.arange(nxf) + .5) / d
    ys = (np.arange(nyf) + .5) / d
    X, Y = np.meshgrid(xs, ys)
    nz_base = base.shape[2]
    for cx, cy, cz, r, rz in PEARL_SPHERES:
        mats = _sphere_layer_materials(base, cx, cy, cz, r, rz)
        if not mats:
            continue
        keys = np.array(sorted(mats))
        vals = np.array([mats[k] for k in keys], np.uint8)

        def material_at(logical_z):
            zb = int(np.clip(np.floor(logical_z), 0, nz_base - 1))
            pos = np.searchsorted(keys, zb)
            if pos < len(keys) and keys[pos] == zb:
                return int(vals[pos])
            # 缺层时取最近的有效层
            if pos > 0 and (pos == len(keys) or abs(keys[pos - 1] - zb) <= abs(keys[pos] - zb)):
                return int(vals[pos - 1])
            return int(vals[min(pos, len(keys) - 1)])

        zf0 = max(0, int(np.floor((cz - rz) * d)))
        zf1 = min(nzf - 1, int(np.ceil((cz + rz) * d)))
        for zf in range(zf0, zf1 + 1):
            zlog = (zf + .5) / d
            dz = (zlog - cz) / rz
            if dz * dz >= 1.0:
                continue
            rr = r * float(np.sqrt(1.0 - dz * dz))
            rad2 = (X - cx) ** 2 + (Y - cy) ** 2
            inside = rad2 <= rr * rr
            # 清掉原 1x 体素壳层在解析球外留下的锯齿“耳朵”；远处立柱不受影响
            halo = rad2 <= (rr + 1.4) ** 2
            sl = out[:, :, zf]
            sl[halo & ~inside] = 0
            sl[inside] = material_at(zlog)

