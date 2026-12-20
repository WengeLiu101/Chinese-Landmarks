"""天安门 4x 重建：三线性（中心对齐）升采样 + 最近邻材料。

为什么不用旋转体
----------------
天安门不是旋转体：主楼、两座观礼台、东西朝房、五座金水桥是**互相独立的方块组**，
按 z 取矩形/圆盘剖面会把它们并成一个整体而丢失结构。改用逐体素三线性插值：

- 二值占据场做中心对齐三线性放大，阈值 0.5 —— 轴对齐的面**位置完全不动**，
  斜屋面/曲面边界落在相邻体素中心的中点，于是台阶被拉成连续斜面；
- 材料从最近邻放大的原模型取，窗棂、脊饰、彩画等细节一个不丢；
- 1x 仍用原 npz，本模块只在 density>1 时调用。

实测：4x 下采样回 1x 的占用 IoU 0.945、1x 体素覆盖 100%。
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


def _resample3(a, k):
    a = a.astype(np.float32)

    def axis(n):
        i = (np.arange(n * k) + .5) / k - .5
        i0 = np.floor(i).astype(int)
        i1 = i0 + 1
        t = (i - i0).astype(np.float32)
        return np.clip(i0, 0, n - 1), np.clip(i1, 0, n - 1), t

    z0, z1, tz = axis(a.shape[2])
    y0, y1, ty = axis(a.shape[1])
    x0, x1, tx = axis(a.shape[0])
    A = a[:, :, z0] * (1 - tz) + a[:, :, z1] * tz
    B = A[:, y0, :] * (1 - ty)[None, :, None] + A[:, y1, :] * ty[None, :, None]
    return B[x0, :, :] * (1 - tx)[:, None, None] + B[x1, :, :] * tx[:, None, None]


def rebuild(inputs, density):
    return {key: _one(value, int(density)) for key, value in inputs.items()}


# ---- 南立面细节（只在 4x 画，1x 保持原样）---------------------------------
# y=82 是城台墙板平面；y=83-84 是突出的栏杆柱。门洞上方 z 19..25 是那条墙带。
FACADE_Y = 82
BAND_Z = (19, 25)
SLOGAN_LEFT = (91, 150)      # x 范围（含）
SLOGAN_RIGHT = (168, 229)
# 作者预留的画框在 x154-164 / z17-29；实测中门洞 x155-165、墙带 z14-28，
# 所以把画框挪到正对中门、贴着墙带：x155-165 / z15-28。
PORTRAIT = (154, 163, 18, 30)      # v9: 10x13 画心+3px金框；作为外挂片画在券脸之外的 y421/422（见 _paint_facade）
PORTRAIT_OLD = (151, 169, 13, 30)  # 清出一块干净的墙板（含两侧栏杆柱）
RED, GOLD, WHITE, DARK, SKIN, SUIT = 2, 3, 11, 6, 12, 13
SLOGAN_LEFT_TEXT = '世界人民大团结万岁'
SLOGAN_RIGHT_TEXT = '中华人民共和国万岁'


def _text_bitmap(text, w, h, size):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new('L', (w, h), 0)
    draw = ImageDraw.Draw(img)
    path = 'C:/Windows/Fonts/msyhbd.ttc'
    try:
        font = ImageFont.truetype(path, size)
    except OSError:
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', size)
    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    draw.text(((w - tw) // 2 - box[0], (h - th) // 2 - box[1]), text, font=font, fill=255)
    # 模型 +x 在立面视角下是反向的：水平翻转，才能从南侧读成正常的从左到右
    return (np.asarray(img) > 127)[:, ::-1]


def _portrait_frame(h, w, t):
    """Bevelled gold frame using direct TTD palette indices 60..67."""
    if t == 1:
        tl, br = [65], [61]
    elif t == 2:
        tl, br = [62, 66], [60, 61]
    else:
        tl = [62, 66] + [65] * (t - 2)
        br = [60, 63] + [61] * (t - 2)
    frame = np.zeros((h, w), np.uint8)
    for k in range(t):
        a, b = tl[min(k, len(tl) - 1)], br[min(k, len(br) - 1)]
        frame[k, k:w - k] = a
        frame[k:h - k, k] = a
        frame[h - 1 - k, k:w - k] = b
        frame[k:h - k, w - 1 - k] = b
    return frame


def _resample_portrait_index(src, h, w):
    """Resample the 50x65 palette-index portrait to the required voxel grid.

    The interior is resized in RGB then re-quantised to the TTD DOS palette;
    the frame is redrawn at the same ~6% thickness as the source. Material
    ids >= 16 are written verbatim as palette indices by renderer.indexed.
    """
    import json
    from pathlib import Path
    from PIL import Image
    palette_path = (Path(__file__).resolve().parents[2]
                    / 'chinese-landmarks' / 'ttd_dos_palette.json')
    pal = np.array(json.loads(palette_path.read_text(encoding='utf-8')), dtype=np.uint8)
    sh, sw = src.shape
    src_border = max(1, int(round(min(sh, sw) * 0.06)))
    interior = pal[src[src_border:sh - src_border, src_border:sw - src_border]]
    t = max(1, int(round(min(h, w) * 0.06)))
    inner_w, inner_h = w - 2 * t, h - 2 * t
    rgb = np.asarray(Image.fromarray(interior).resize((inner_w, inner_h), Image.LANCZOS),
                     dtype=np.float32)
    ids = np.arange(18, min(215, len(pal)), dtype=np.uint8)
    ids = ids[~((ids >= 80) & (ids <= 87)) & ~((ids >= 198) & (ids <= 205))]
    palette_rgb = pal[ids].astype(np.float32)
    dist = ((rgb[:, :, None, :] - palette_rgb[None, None, :, :]) ** 2).sum(axis=3)
    quant = ids[np.argmin(dist, axis=2)]
    out = _portrait_frame(h, w, t)
    out[t:h - t, t:w - t] = quant
    return out


def _portrait_materials(h, w, border=None):
    """Mao portrait from the photo-derived TTD-palette map.

    mao_portrait_idx.png is 50x65: 44x59 (interior) quantised from the
    reference photo to the TTD palette, surrounded by a 3px bevelled gold
    frame using direct palette indices 60..67 (real frame border ratio
    0.3m/5m ~ 6%, 3/50 = 6%). It is used verbatim when (h, w) matches and
    resampled (40x52 at density 4, 10x13 at 1x) otherwise.
    """
    from pathlib import Path
    from PIL import Image
    preset = Path(__file__).resolve().parent / 'mao_portrait_idx.png'
    if preset.exists():
        arr = np.array(Image.open(preset))
        if arr.ndim == 2:
            arr = arr.astype(np.uint8)
            if arr.shape == (h, w):
                return arr
            if h > 2 and w > 2:
                return _resample_portrait_index(arr, h, w)
    return _portrait_procedural(h, w, border)


def _portrait_procedural(h, w, border=None):
    """Procedural fallback shared by the original 4x facade painter."""
    BG, SUIT, SKIN, HAIR, BROWN, SHADE = 14, 13, 12, 6, 10, 15
    if border is None:
        border = max(1, int(round(w * 0.02)))        # 金框边：约画幅宽 2%（55 点宽 → 1 点）
    m = np.zeros((h, w), np.uint8)                   # 0 = 不画（露出金框）
    inner = np.zeros((h, w), bool)
    inner[border:h - border, border:w - border] = True
    m[inner] = BG
    yy, xx = np.mgrid[0:h, 0:w]
    cx = w / 2
    # ---- 头：冠 10%h，颏 58%h；宽 47%w ----
    y0, y1 = h * 0.10, h * 0.58
    H = y1 - y0
    cy = (y0 + y1) / 2
    rx = min(w * 0.235, H * 0.37)

    def blob(cx_, cy_, rx_, ry_, p=2.0):
        return (np.abs((xx - cx_) / max(rx_, .6)) ** p
                + np.abs((yy - cy_) / max(ry_, .6)) ** p) <= 1

    # 上颅 + 方颏 两个椭圆的并集
    head = blob(cx, y0 + H * 0.40, rx, H * 0.42) | blob(cx, y1 - H * 0.19, rx * 0.84, H * 0.21)
    # 脖子（短粗，先画，头和衣会压住）
    m[(np.abs(xx - cx) < rx * 0.56) & (yy > y1 - H * 0.10) & (yy < h * 0.655)] = SKIN
    m[(np.abs(xx - cx) < rx * 0.30) & (yy > y1 - H * 0.02) & (yy < h * 0.655)] = SHADE   # 颌下阴影
    # ---- 中山装：肩线自颈侧向画边下斜 ----
    edge = h * 0.615 + h * 0.055 * np.clip(np.abs(xx - cx) / (w / 2), 0, 1) ** 1.4
    m[(yy > edge) & (np.abs(xx - cx) < w * 0.5)] = SUIT
    # 立领：领口上沿一道暗线（立领比肩高）
    m[(np.abs(xx - cx) < rx * 0.62) & (np.abs(yy - h * 0.612) < max(1.0, h * 0.015))] = HAIR
    # 纽扣（小、深色；不做深色门襟——一条黑线像拉链）
    for fy in (0.715, 0.775, 0.835, 0.895):
        m[(np.abs(xx - cx) < max(1.1, w * 0.013)) & (np.abs(yy - h * fy) < max(0.8, h * 0.009))] = BROWN
    # ---- 头 ----
    m[head] = SKIN
    # 发：整顶覆盖，M 形发际线（两鬓下压），两鬓短发
    hairline = y0 + H * (0.20 + 0.15 * np.clip(np.abs(xx - cx) / rx, 0, 1) ** 2)
    m[blob(cx, cy - H * 0.01, rx * 1.03, H * 0.50) & (yy < hairline)] = HAIR
    for sx in (-1, 1):
        m[blob(cx + sx * rx * 0.94, y0 + H * 0.30, rx * 0.12, H * 0.18)] = HAIR
    # 眉（1 点高，比眼宽）
    for sx in (-1, 1):
        ex = cx + sx * rx * 0.40
        m[(np.abs(xx - ex) < max(1.6, rx * 0.20)) & (np.abs(yy - (y0 + H * 0.375)) < max(0.8, H * 0.020))] = HAIR
    # 眼（1 点高、3 点宽）
    for sx in (-1, 1):
        ex = cx + sx * rx * 0.38
        m[(np.abs(xx - ex) < max(1.3, rx * 0.12)) & (np.abs(yy - (y0 + H * 0.445)) < max(0.7, H * 0.017))] = HAIR
    # 鼻：一侧鼻梁淡阴影（1~2 点宽），到鼻底为止，不加鼻底横条（会像胡子）
    m[(np.abs(xx - (cx - max(0.9, rx * 0.10))) < max(0.9, w * 0.013))
      & (yy > y0 + H * 0.455) & (yy <= y0 + H * 0.635)] = SHADE
    # 嘴：1 点高的横线、7 点宽
    mouth = (np.abs(xx - cx) < max(2.4, rx * 0.25))
    m[mouth & (np.abs(yy - (y0 + H * 0.755)) < max(0.7, H * 0.014))] = BROWN
    return m


def _paint(vol, d, x0, x1, z0, z1, materials, y_1x, clear_above_from=None, skip_zero=False):
    """把 4x 材质图贴到 (x0..x1, z0..z1) 的立面上。"""
    h, w = materials.shape
    x_start, z_start = x0 * d, z0 * d
    y = y_1x * d + d - 1
    X = vol.shape[0]
    for v in range(h):
        for u in range(w):
            # 位图第 0 行是**顶部**，模型 z 越大越高 → 必须倒着贴，否则整张图上下颠倒
            x, z = x_start + u, z_start + (h - 1 - v)
            if not (0 <= x < X and 0 <= z < vol.shape[2]):
                continue
            if clear_above_from is not None:
                vol[x, clear_above_from * d:(clear_above_from + 8) * d, z] = 0
            if skip_zero and materials[v, u] == 0:
                continue
            vol[x, y, z] = materials[v, u]


def _paint_facade(vol, d):
    band_h = (BAND_Z[1] - BAND_Z[0] + 1) * d
    for (xa, xb), text in ((SLOGAN_LEFT, SLOGAN_LEFT_TEXT), (SLOGAN_RIGHT, SLOGAN_RIGHT_TEXT)):
        w = (xb - xa + 1) * d
        bits = _text_bitmap(text, w, band_h, size=int(band_h * 0.92))
        board = np.full(bits.shape, RED, np.uint8)
        board[bits] = GOLD
        # 清掉突出的栏杆柱，让标语板是一块平面
        _paint(vol, d, xa, xb, BAND_Z[0], BAND_Z[1], board, FACADE_Y, clear_above_from=FACADE_Y + 1)

    # v9：毛主席像改挂在门框最外侧（墙面/白券脸的前一层），真正“压在门框外面”。
    # 旧实现画在 y=81..82 墙内凹槽，白券脸在 y=83..84 更靠前，斜视角下白拱会
    # 盖住画像下沿（看起来像画像塞在门框后面）。现在把画像挂片放到 y=84 前
    # 凸出层（亚体素索引 421..422，比券脸 419/420 更前），并沿等距视线方向
    # (1,1,1) 同步平移 x/z 相同亚体素量，保持画面像素坐标与旧挂片完全一致。
    x0, x1, z0, z1 = PORTRAIT
    w, h = (x1 - x0 + 1) * d, (z1 - z0 + 1) * d
    old_y_center = ((FACADE_Y - 1) * d + (FACADE_Y + 1) * d - 1) / 2.0
    y_lo = ARCH_EDGE_Y * d + 1                     # 421: 券脸凸出层 420 之外
    y_layers = (y_lo, y_lo + 1)                    # 421..422 两层亚体素（0.4 厚）
    shift = int(round((sum(y_layers) / 2.0) - old_y_center))   # 12 亚体素
    xa, xb = x0 * d + shift, (x1 + 1) * d + shift
    za, zb = z0 * d + shift, (z1 + 1) * d + shift
    nx, ny, nz = vol.shape
    # 先清掉 1x 模型里原有的小幅旧画像/旧金框（位于 y=85 原模型砖雕带，
    # 它比新挂片更靠前，会把蓝色旧衣领露在新框下沿外），再清新挂片正前方
    # （y 更大）可能挡住挂片的原模型栏杆/檐口碎块。
    ox0, ox1, oz0, oz1 = PORTRAIT_OLD
    vol[ox0 * d:(ox1 + 1) * d, (FACADE_Y + 1) * d:(FACADE_Y + 6) * d,
        oz0 * d:(oz1 + 1) * d] = 0
    yclear0 = y_layers[-1] + 1
    yclear1 = min(ny, yclear0 + 10)
    mg = 4
    vol[max(0, xa - mg):min(nx, xb + mg), yclear0:yclear1,
        max(0, za - mg):min(nz, zb + mg)] = 0
    portrait = _portrait_materials(h, w)
    portrait = np.where(portrait == 0, GOLD, portrait)   # 1px 边框→金色
    blk = portrait[::-1, :]                              # 行号换成 z 升序
    m3 = blk != 0
    for yy in y_layers:
        seg = vol[xa:xb, yy, za:zb]                      # (x, z)
        seg[m3.T] = blk.T[m3.T]


def _ridge_ornaments(vol, d):
    """主脊两端的鸱吻（几何级细节，B）：在 1x 模型里只是脊端的一两个体素，
    4x 下补成实体小构件——深色座 + 金色顶，高约 4 个模型单位。
    只作用于 density>1 的重建结果，1x 不变。
    """
    for x0 in (113, 199):
        xa, xb = x0 * d, (x0 + 8) * d
        ya, yb = 47 * d, 53 * d
        za, zb = 70 * d, 75 * d
        vol[xa:xb, ya:yb, za:zb] = 6
        vol[xa + 2 * d:xb - 2 * d, ya + 2 * d:yb - 2 * d, za + 2 * d:zb] = 3


# ---- 4x 几何级细节（只在 density>1 的重建结果上做，1x 不经过这里）---------
def _roof_ribs(vol, d):
    """瓦垄做成真实凸起的 1 体素瓦脊，而不是只在着色里压暗。"""
    nx, ny, nz = vol.shape
    B = 16  # 模型单位/块
    for xm0 in range(68, 252, B):
        xa, xb = xm0 * d, min((xm0 + B) * d, nx)
        for ym0 in range(12, 88, B):
            ya, yb = ym0 * d, min((ym0 + B) * d, ny)
            sub = vol[xa:xb, ya:yb, :]
            if sub.size == 0:
                continue
            occ = sub > 0
            anyxy = occ.any(axis=2)
            if not anyxy.any():
                continue
            topz = nz - 1 - np.argmax(occ[:, :, ::-1], axis=2)
            xi = np.arange(xb - xa)[:, None]
            yi = np.arange(yb - ya)[None, :]
            topmat = sub[xi, yi, topz]
            xv = (xa + np.arange(xb - xa))[:, None]
            yv = (ya + np.arange(yb - ya))[None, :]
            mask = anyxy & (topmat == 3) & (topz > 15 * d) & (topz < nz - 2)
            # 正脊在 y≈48；正/背坡瓦垄沿 y，歇山两侧（|x-120| 大）瓦垄沿 x
            hip = np.abs(xv - 160 * d) > 56 * d
            rib = np.where(hip, (yv % d) == 0, (xv % d) == 0)
            crest = np.abs(yv - 48 * d) < max(1, d // 3)
            sel = mask & (rib | crest)
            if not sel.any():
                continue
            xs, ys = np.nonzero(sel)
            zs = topz[xs, ys] + 1
            ok = zs < nz
            xs, ys, zs = xs[ok], ys[ok], zs[ok]
            ok = vol[xa + xs, ya + ys, zs] == 0
            vol[xa + xs[ok], ya + ys[ok], zs[ok]] = 3


def _wall_courses(vol, d):
    """城台正面红墙的砖缝做成真实凹缝（只刻表面 1 体素，吃光照/阴影）。"""
    nx, ny, nz = vol.shape
    y0, y1 = 68 * d, 96 * d
    z0, z1 = 2 * d, 30 * d
    B = 20
    for xa in range(60 * d, 260 * d, B * d):
        xb = min(xa + B * d, 260 * d, nx)
        sub = vol[xa:xb, y0:y1, z0:z1]
        occ = sub > 0
        anyc = occ.any(axis=1)
        if not anyc.any():
            continue
        yrev = np.argmax(occ[:, ::-1, :], axis=1)
        yidx = (y1 - y0 - 1) - yrev
        ymat = np.take_along_axis(sub, yidx[:, None, :], axis=1)[:, 0, :]
        nxb, nzb = xb - xa, z1 - z0
        xv = (xa + np.arange(nxb))[:, None]
        zv = (z0 + np.arange(nzb))[None, :]
        xm, zm = xv / d, zv / d
        # 标语/毛主席像所在的立面带不动
        skip = (((zm >= 19) & (zm <= 25) & (((xm >= 90) & (xm <= 151)) | ((xm >= 167) & (xm <= 230))))
                | ((zm >= 14) & (zm <= 29) & (xm >= 156) & (xm <= 168)))
        course = (zv % d) == 0
        joint = ((xv + ((zv // d) & 1) * d) % (2 * d)) == 0
        mask = anyc & (ymat == 2) & (zm >= 3) & (zm <= 28) & ~skip & (course | joint)
        mask &= yidx > 0
        if not mask.any():
            continue
        xs, zs = np.nonzero(mask)
        ys = yidx[xs, zs]
        back = sub[xs, ys - 1, zs] > 0
        xs, ys, zs = xs[back], ys[back], zs[back]
        sub[xs, ys, zs] = 0


def _parapet_posts(vol, d):
    """城台女儿墙上的望柱：沿正面每 2 个模型单位竖起一根白石柱。"""
    nx, ny, nz = vol.shape
    y0, y1 = 70 * d, 90 * d
    z0, z1 = 27 * d, 36 * d
    step = 2 * d
    width = max(1, (d + 2) // 3)
    height = max(2, d)
    for xv in range(60 * d, 260 * d):
        sub = vol[xv, y0:y1, z0:z1]
        idx = np.argwhere(sub == 11)
        if len(idx) == 0:
            continue
        top = idx[:, 1].max()
        ys = idx[idx[:, 1] == top, 0]
        yc = int(np.median(ys)) + y0
        if (xv % step) < width:
            ztop = z0 + top
            ya, yb = max(0, yc - width), min(ny, yc + width + 1)
            za, zb = ztop + 1, min(nz, ztop + 1 + height)
            if zb > za:
                cur = vol[xv, ya:yb, za:zb]
                cur[cur == 0] = 11


# ---- 4x 券门 / 金水河解析重建 -------------------------------------------
# 5 座券门在 1x 模型里是阶梯状体素洞（宽 9~11、顶 z15~19），4x 放大后
# 上弧呈折线/被画像底边切平。这里按实测门中心/半宽在密网格上重挖半圆拱，
# 洞壁用同一套解析圆弧，外观恢复连续弧线；1x 不经过本函数。
# (cx, half_width, apex_z) —— 模型逻辑单位；中央门略降低到画像底边 z15 以下，
# 其余四门保持原整体高度，拱顶均为严格半圆（spring = apex - half_width）。
ARCH_GATES = (
    (106.0, 5.0, 16.0),
    (132.0, 5.0, 17.0),
    (160.5, 5.5, 19.0),
    (189.5, 4.5, 17.0),
    (215.5, 4.5, 16.0),
)
ARCH_WALL_Y = (79, 84)       # 城台墙体 y 范围（体素索引，含 79..83）
ARCH_EDGE_Y = 84             # 券脸石突出墙面一层（高密度索引 84*d-1 / 84*d）
ARCH_RING_W = 1.05           # 券脸石带宽（模型逻辑单位）


def _arch_masks(x, z, cx, hw, apex):
    """x, z 为逻辑坐标数组；返回 (洞口内, 券脸环带)。"""
    spring = apex - hw
    dx = x - cx
    circular = z > spring
    # 洞口形状：直墙 + 半圆拱顶（同一半径 hw）
    inner = np.where(circular, dx * dx + (z - spring) ** 2 <= hw * hw,
                     np.abs(dx) <= hw)
    outer_r = hw + ARCH_RING_W
    outer = np.where(circular, dx * dx + (z - spring) ** 2 <= outer_r * outer_r,
                     np.abs(dx) <= outer_r)
    ring = outer & ~inner
    return inner, ring


def _arch_openings(vol, d):
    """在 4x 密网格上按解析半圆重挖五座门洞（在贴标语/画像之前执行）。"""
    nx, ny, nz = vol.shape
    xs = (np.arange(nx) + .5) / d
    ys = (np.arange(ny) + .5) / d
    for cx, hw, apex in ARCH_GATES:
        xsel = np.where((xs > cx - hw - ARCH_RING_W - .5) & (xs < cx + hw + ARCH_RING_W + .5))[0]
        ysel = np.arange(ARCH_WALL_Y[0] * d, min(ny, ARCH_WALL_Y[1] * d))
        zmax = min(nz, int(np.ceil((apex + 0.05) * d)) + 1)
        X, Z = np.meshgrid(xs[xsel], (np.arange(zmax) + .5) / d, indexing='ij')
        inner, ring = _arch_masks(X, Z, cx, hw, apex)
        zlo = 3 * d
        if zmax <= zlo:
            continue
        block = vol[np.ix_(xsel, ysel, np.arange(zlo, zmax))]
        inner3 = inner[:, zlo:zmax] & (Z[:, zlo:zmax] >= 3.0)
        # 只清门洞内部；墙外的部分保持原样（地面等）
        block[np.broadcast_to(inner3[:, None, :], block.shape)] = 0
        vol[np.ix_(xsel, ysel, np.arange(zlo, zmax))] = block


def _arch_rings(vol, d):
    """在城台前墙面重画连续白石券脸（沿半圆拱 + 两侧门柱）。"""
    nx, ny, nz = vol.shape
    xs = (np.arange(nx) + .5) / d
    ys = (np.arange(ny) + .5) / d
    y_front = min(ny - 1, ARCH_EDGE_Y * d - 1)
    y_tip = min(ny - 1, ARCH_EDGE_Y * d)
    for cx, hw, apex in ARCH_GATES:
        xsel = np.where((xs > cx - hw - ARCH_RING_W - .5) & (xs < cx + hw + ARCH_RING_W + .5))[0]
        zmax = min(nz, int(np.ceil((apex + ARCH_RING_W + .05) * d)) + 1)
        X, Z = np.meshgrid(xs[xsel], (np.arange(zmax) + .5) / d, indexing='ij')
        inner, ring = _arch_masks(X, Z, cx, hw, apex)
        # 券脸石从地面一直到拱顶外缘；只画在实心墙体前表面
        ring &= (Z >= 0.0)
        zi = np.arange(zmax)
        # 前脸白石券脸只保留最前 2 个亚层；门洞内侧（拱腹）整段厚度压成
        # 深色石壁，避免斜视角下从白框里面露出一条红色侧壁，像第二个红门框。
        for yy in range(ARCH_WALL_Y[0] * d, min(ny, y_front)):
            sl = vol[np.ix_(xsel, [yy], zi)][:, 0, :]
            sl[ring] = 6
            vol[np.ix_(xsel, [yy], zi)] = sl[:, None, :]
        for yy in (y_front, y_tip):
            if yy < 0 or yy >= ny:
                continue
            sl = vol[np.ix_(xsel, [yy], zi)][:, 0, :]
            sl[ring] = 11
            vol[np.ix_(xsel, [yy], zi)] = sl[:, None, :]


def _river_ground(vol, d):
    """4x 金水河：把 1x 阶梯河岸换成平滑二次曲线河道（宽度 17 恒定）。

    原模型 z=0 的 material 7 河面在 x 方向每 ~15 格跳 1 格 y，4x 放大后
    形成 3px 的锯齿台阶。按实测中心线 y_c(x)=114.5+10*((x-160)/156)^2、
    半宽 8.5 重画河面（x 4..316），岸线变成连续平滑弧线。
    """
    nx, ny, nz = vol.shape
    xs = (np.arange(nx) + .5) / d
    ys = (np.arange(ny) + .5) / d
    yc = 114.5 + 10.0 * ((xs[:, None] - 160.0) / 156.0) ** 2
    dy = np.abs(ys[None, :] - yc)
    water = (xs[:, None] >= 4.0) & (xs[:, None] < 316.0) & (dy <= 8.5)
    vol[:, :, 0] = np.where(water, 7, 1).astype(vol.dtype)


# ---- 平时状态的观礼台：红色斜坡台阶平台 + 白石踏步/后沿栏杆 -------------
# 原模型两座看台是密集的白色棋盘台阶 + 红色独立座椅，放大后颗粒很碎。
# 现实中天安门两侧的固定观礼台是 1954 年建成的永久性建筑（北高南低、
# 阶梯式平台、红色基座、白色栏杆），座椅只在阅兵/庆典前临时加装；平时
# 拆除座椅后是连续的红色台阶平台。这里重建为干净的台阶剖面 + 白石
# 楼梯分隔带 + 后沿白石栏杆，两座看台镜像对称。
STAND_X = (9, 247)            # 左右看台最西/最东一列的模型 x 起点（宽 64）
STAND_Y = (47, 96)            # 后沿 y=47 到前沿 y=95
STAND_AISLES = (9, 10, 20, 21, 31, 32, 42, 43, 53, 54)   # 五条白石踏步

def _stand_top(y):
    """看台在模型 y 行的顶面体素 z（北高南低，每级约 2~3 体素）。"""
    if y <= 47:
        return 23
    if y <= 54:
        return 21
    if y <= 61:
        return 18
    if y <= 67:
        return 16
    if y <= 74:
        return 13
    if y <= 80:
        return 11
    if y <= 86:
        return 9
    if y <= 93:
        return 8
    return 6

def _reviewing_stands(vol, d):
    """在密网格上重画两座固定观礼台；1x（d=1）与 4x/5x 使用同一剖面。"""
    nx, ny, nz = vol.shape
    ntops = [_stand_top(y) for y in range(STAND_Y[0], STAND_Y[1])]
    max_top = max(ntops)
    Z = (max_top + 1) * d
    if Z > nz:
        raise ValueError((Z, nz))
    lx = np.arange(64 * d) // d
    ly = np.arange(STAND_Y[0] * d, STAND_Y[1] * d) // d
    shape = (64 * d, len(ly), Z)
    top = np.broadcast_to(np.array([_stand_top(int(y)) for y in ly], dtype=np.int16)[None, :, None], shape)
    zl = np.broadcast_to((np.arange(Z) // d)[None, None, :], shape)
    occ = (zl >= 1) & (zl <= top)
    mat = np.zeros(shape, np.uint8)
    mat[occ] = 2                         # 踏面亮红
    mat[occ & (zl < top)] = 4            # 立面/侧墙深红
    aisles = np.isin(lx, STAND_AISLES)[:, None, None]
    mat[occ & aisles] = 11               # 五条白石楼梯
    back = (ly == STAND_Y[0])[None, :, None]
    mat[occ & back] = 11                 # 后沿白石栏杆/压顶
    front = (ly >= 94)[None, :, None]
    mat[occ & front] = 4
    mat[occ & front & (zl == top)] = 11  # 前沿白石压顶
    side = ((lx == 0) | (lx == 63))[:, None, None]
    mat[occ & side & (zl == top)] = 11   # 两侧墙顶白石压顶
    clear_end = min(nz, 28 * d)
    for x0 in STAND_X:
        xa, xb = x0 * d, (x0 + 64) * d
        if xb > nx:
            raise ValueError((xb, nx))
        vol[xa:xb, STAND_Y[0] * d:STAND_Y[1] * d, d:clear_end] = 0
        vol[xa:xb, STAND_Y[0] * d:STAND_Y[1] * d, d:Z] = mat[:, :, d:]


def _one(volume, d):
    occ = _resample3_occ(volume, d)
    material = _nearest_material(volume, d)
    out = np.where(occ, material, 0).astype(volume.dtype)
    _river_ground(out, d)
    _arch_openings(out, d)
    _paint_facade(out, d)
    _roof_ribs(out, d)
    _wall_courses(out, d)
    _arch_rings(out, d)
    _parapet_posts(out, d)
    _reviewing_stands(out, d)
    return out
