"""天坛 4x 重建：把 1x 体素模型按「旋转体」重新解析，而不是模糊升采样。

为什么能做旋转体
----------------
实测 1x 模型的每一层横截面都是**圆盘**（r=2/10/15/22/35/50/66 切片全部是圆，
方圆误差 < 1%），只有朝向 0°/90°/180°/270° 的 4 条台阶凸出圆外。所以：

    material = M[z][r]     (二维：高度 × 半径)

完整描述这个建筑（地台和台阶单独处理）。把这个二维剖面按中心对齐做双线性
放大 4 倍，再按半径旋转生成 3D —— 圆是解析圆、屋面斜坡是连续斜面，
不会出现 1x 体素的台阶。

1x 模型本身保持不变：本模块只在 density>1 时被调用。
"""
import numpy as np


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


def _angular_profile(model, center, radius_limit, stair_exclusion=14.0):
    """把 3D 模型压成 M[z][r]（取各角度上的众数，排除 4 条台阶扇区）。"""
    nx, ny, nz = model.shape
    cx, cy = center
    angles = np.deg2rad(np.arange(0, 360, 2.0))
    # 排除正东西南北 ±stair_exclusion 度：台阶会把半径撑出去
    keep = np.ones_like(angles, bool)
    for a0 in (0, 90, 180, 270):
        keep &= np.abs((np.angle(np.exp(1j * (angles - np.deg2rad(a0)))))) > np.deg2rad(stair_exclusion)
    angles = angles[keep]

    rr = np.arange(radius_limit) + .5          # 半径采样点（体素中心）
    xs = np.floor(cx + np.outer(rr, np.cos(angles))).astype(int)
    ys = np.floor(cy + np.outer(rr, np.sin(angles))).astype(int)
    inside = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny)
    xs_c = np.clip(xs, 0, nx - 1)
    ys_c = np.clip(ys, 0, ny - 1)

    prof = np.zeros((nz, radius_limit), model.dtype)
    for z in range(nz):
        vals = model[xs_c, ys_c, z] * inside
        # 每个半径上取众数（非零优先：圆盘内部必须是有材料的）
        for k in range(radius_limit):
            # 众数必须**包含 0**：否则只要有一个角度有材料就把该半径算实心，
            # 等效半径会外扩 2~3 个体素（实测多出 22% 体积）。
            prof[z, k] = np.bincount(vals[k]).argmax()
    return prof


def _resample2d(a, k):
    """中心对齐的双线性放大（不用 ndimage.zoom，避免半体素偏移）。"""
    h, w = a.shape
    zi = (np.arange(h * k) + .5) / k - .5
    ri = (np.arange(w * k) + .5) / k - .5
    z0 = np.floor(zi).astype(int); z1 = z0 + 1; tz = zi - z0
    r0 = np.floor(ri).astype(int); r1 = r0 + 1; tr = ri - r0
    z0c = np.clip(z0, 0, h - 1); z1c = np.clip(z1, 0, h - 1)
    r0c = np.clip(r0, 0, w - 1); r1c = np.clip(r1, 0, w - 1)
    tmp = a[z0c] * (1 - tz)[:, None] + a[z1c] * tz[:, None]
    return tmp[:, r0c] * (1 - tr) + tmp[:, r1c] * tr


def _revolve(profile4, density, size_xy, size_z, center4):
    """把 M4[z][k] 绕轴旋转成 3D 体素（k 是 4x 半径下标）。"""
    nz4, nr4 = profile4.shape
    cx, cy = center4
    xs = np.arange(size_xy) + .5 - cx
    ys = np.arange(size_xy) + .5 - cy
    r = np.hypot(xs[None, :], ys[:, None]) / density      # 回到 1x 半径
    k = np.rint(r * density - .5).astype(int)
    valid = (k >= 0) & (k < nr4)
    k = np.clip(k, 0, nr4 - 1)
    vol = np.zeros((size_xy, size_xy, size_z), profile4.dtype)
    for z in range(min(nz4, size_z)):
        row = profile4[z][k]
        vol[:, :, z] = np.where(valid, row, 0)
    return vol


def _add_mouldings(out, d):
    """在台基每层顶沿加一圈**突出**的须弥座檐口（几何级细节，B）。

    geometry.json 的台基半径/高度是渲染器坐标；模型坐标 = geo*1.3。
    檐口向外挑 0.8 个模型单位、厚 0.45，实体补白石材（m11）。
    只在 density>1 的解析重建里做，1x 模型不变。
    """
    nx, ny, nz = out.shape
    cx, cy = nx / 2, ny / 2
    xs = (np.arange(nx) + .5 - cx) / d
    ys = (np.arange(ny) + .5 - cy) / d
    r = np.hypot(xs[:, None], ys[None, :])
    for r_geo, z_geo in ((28, 4), (24, 8), (20, 12)):
        rr = r_geo * 1.3
        zt = z_geo * 1.3
        ring = (r > rr - .3) & (r < rr + .9)
        z0 = max(0, int((zt - .45) * d))
        z1 = min(nz, int(zt * d))
        for z in range(z0, z1):
            out[:, :, z][ring] = 11


def rebuild(inputs, density):
    """inputs: {'model': 1x 数组}；返回 density 倍的数组。"""
    base = inputs['model']
    nx, ny, nz = base.shape
    assert nx == ny
    d = int(density)
    center = (nx / 2, ny / 2)
    # 半径上限覆盖到方形地台的对角，但剖面只对圆盘有效，地台另行保留
    radius_limit = int(np.ceil(np.hypot(nx / 2, ny / 2))) + 1
    prof = _angular_profile(base, center, radius_limit)

    # 二维剖面只用来定**轮廓**：双线性放大 + 0.5 阈值 → 解析圆/连续斜面。
    # 材料不能取自剖面——按角度取众数会把只占少数角度的细节（m4 窗带只有 220
    # 个体素，实测全丢）抹平；改为从最近邻放大的原模型取材料，细节原样保留。
    occ4 = _resample2d((prof != 0).astype(np.float32), d) > .5
    mask = _revolve(np.where(occ4, 1, 0).astype(np.uint8), d, nx * d, nz * d,
                    (nx * d / 2, ny * d / 2)) != 0

    stretched = np.repeat(np.repeat(np.repeat(base, d, 0), d, 1), d, 2)
    material = _nearest_material(base, d)

    # 地台（z=0 整层方形）与 4 条台阶：比旋转体明显更外的体素，保留原几何
    extra = _asymmetric_extra(stretched, mask, d)

    out = np.where(mask, material, 0)
    out = np.where(extra != 0, extra, out)
    _add_mouldings(out, d)
    return out.astype(base.dtype)


def _asymmetric_extra(stretched, vol, d):
    """保留比旋转体「明显更外」的体素（台阶、地台），丢掉 ±半体素的锯齿边。"""
    out = np.zeros_like(stretched)
    for z in range(stretched.shape[2]):
        s = stretched[:, :, z]
        if not s.any():
            continue
        v = vol[:, :, z]
        if not v.any():
            out[:, :, z] = s           # 旋转体这一层是空的（地台）
            continue
        ys, xs = np.nonzero(v)
        cx, cy = (s.shape[0] - 1) / 2 + .5, (s.shape[1] - 1) / 2 + .5
        rv = np.hypot(xs + .5 - cx, ys + .5 - cy).max()
        yy, xx = np.indices(s.shape)
        r = np.hypot(xx + .5 - cx, yy + .5 - cy)
        out[:, :, z] = np.where(r > rv + .5 * d, s, 0)
    return out
