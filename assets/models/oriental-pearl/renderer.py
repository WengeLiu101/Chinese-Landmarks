"""Oriental Pearl surface adapter; projection and lighting live in render_core."""
from pathlib import Path
import json, math, sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / 'chinese-landmarks'))
from plaza_material import ZOOM, DENSITY, paving, px
from render_core import trace_model, shade, indexed, finish, DEFAULT_SCENE, PEARL_SAMPLING
W, H = px(192, 336)
ORIGIN = px(96, 240)

def render(model, view, *, core, factor=1.3, lighting=DEFAULT_SCENE):
    """Pixel-centre orthographic export, material ramps and direct-light shadows."""
    frame = trace_model(model, view, (W, H), ORIGIN, PEARL_SAMPLING)
    acore = np.rot90(core, view, axes=(0, 1))
    point, xyz, hit, mat = frame.point, frame.xyz, frame.hit, frame.mat
    normal = frame.normal
    gx, gy, gm = frame.gx, frame.gy, frame.gm
    gi, gj, gmat = frame.gi, frame.gj, frame.gmat
    geometry=json.loads((ROOT/'geometry.json').read_text())
    # Inverse geometry transform for attached normals/panels only.
    # Map the translated 80x80 cropped model back to the 160x160 source
    # in each rotated frame. This preserves all existing analytic normals.
    crop_offsets = [(40,40,0)] * 4
    shape_point = (point + crop_offsets[view] - [80,80,0]) / factor + [80,80,0]
    # xyz 是**逻辑**坐标（trace_model 已除以 DENSITY），而 acore 是高密度数组；
    # 直接用它索引会在 density>1 时读到错误体素（通常为 0），导致 4x 下
    # 所有解析法线/拼缝静默失效——东方明珠因此变成一片麻点（2026-11-24 修）。
    _fi = np.minimum(frame.xyz_fine, np.array(acore.shape) - 1)
    core_hit = hit & (acore[_fi[:,:,0], _fi[:,:,1], _fi[:,:,2]] != 0)
    def rotate(x,y):
        for _ in range(view): x,y=159-y,x
        return x,y
    # Track surfaces whose normals are rebuilt analytically; any leftover
    # voxel geometry (feet/pods) also gets axis-aligned/radial normals below.
    analytic = np.zeros((H, W), bool)
    # Cylindrical tubes, including continuous inclined struts.
    for j,(cx0,cy0) in enumerate(geometry['columns']):
        cx,cy=rotate(cx0,cy0)
        d=shape_point-[cx+.5,cy+.5,0]
        length=np.linalg.norm(d[:,:,:2],axis=2)
        m=core_hit&(mat==1)&(length<3.3)&(shape_point[:,:,2]<143)
        radial=d.copy(); radial[:,:,2]=0
        radial/=np.maximum(length[:,:,None],.01)
        normal[m]=radial[m]
        analytic[m] = True
        deg=[90,210,330][j]*math.pi/180
        fx0,fy0=80+round(25*math.cos(deg)),80+round(25*math.sin(deg))
        fx,fy=rotate(fx0,fy0)
        start=np.array([fx+.5,fy+.5,3.5])
        axis=np.array([cx-fx,cy-fy,34.])
        t=np.clip(((shape_point-start)*axis).sum(axis=2)/(axis@axis),0,1)
        radial=shape_point-(start+t[:,:,None]*axis)
        length=np.linalg.norm(radial,axis=2)
        m=core_hit&(mat==1)&(length<3.3)&(shape_point[:,:,2]<39)
        normal[m]=(radial/np.maximum(length[:,:,None],.01))[m]
        analytic[m] = True
        # 斜撑中段深色节点小球（m6）：仅 4x 用解析球面法线；1x 画面
        # 必须逐字节保持不动，所以保留旧的体素法线。
        if ZOOM > 1:
            jc = start + 0.519 * axis
            jd = shape_point - jc
            jl = np.linalg.norm(jd, axis=2)
            jm = core_hit & (mat == 6) & (jl < 3.4) & (np.abs(shape_point[:,:,2] - jc[2]) < 3.1)
            normal[jm] = (jd / np.maximum(jl[:,:,None], .01))[jm]
            analytic[jm] = True

    pearl_regions=[]
    for pearl in geometry['pearls']:
        cx,cy,cz=pearl['center']; cx,cy=rotate(cx,cy)
        r,rz=pearl['r'],pearl['rz']
        d=shape_point-[cx+.5,cy+.5,cz+.5]
        distance=(d[:,:,0]**2+d[:,:,1]**2)/(r+.9)**2+d[:,:,2]**2/(rz+.9)**2
        m=core_hit&(distance<=1.15)
        radial=d/np.array([r*r,r*r,rz*rz])
        radial/=np.maximum(np.linalg.norm(radial,axis=2)[:,:,None],.01)
        normal[m]=radial[m]
        analytic[m] = True
        phi=np.arctan2(d[:,:,1],d[:,:,0])-view*math.pi/2
        lat=np.arcsin(np.clip(d[:,:,2]/(rz+.5),-1,1))
        pearl_regions.append((m,phi,lat))
    if ZOOM > 1:
        # 4x 圆形底座特调：三层圆台是解析圆柱（模型半径/1.3 到 shape 坐标），
        # 水平顶面法线 (0,0,1)，侧壁径向法线；同时清除整个建筑面的体素
        # 阶梯自遮挡（柱子/斜腿/底座不再满屏麻点；地面投影阴影 gshadow 保留）。
        sr = np.hypot(shape_point[:,:,0] - 80.5, shape_point[:,:,1] - 80.5)
        sz = shape_point[:,:,2]
        lower = hit & (sz <= 3.30) & (sr <= 18.80)
        upper = hit & (sz > 3.30) & (sz < 7.80) & (sr <= 18.20) & np.isin(mat, (1, 3, 6))
        base_zone = lower | upper
        top_lower = lower & (np.abs(sz - 4.0/1.3) < 0.22)
        top_cap = upper & (np.abs(sz - 10.0/1.3) < 0.22)
        base_top = top_lower | top_cap
        base_side = base_zone & ~base_top
        radial = np.stack([shape_point[:,:,0] - 80.5, shape_point[:,:,1] - 80.5, np.zeros_like(sz)], axis=2)
        radial /= np.maximum(np.linalg.norm(radial, axis=2)[:,:,None], 0.01)
        normal[base_top] = (0, 0, 1)
        normal[base_side] = radial[base_side]
        analytic |= base_zone
        # 其余小块体素结构（底座外的脚座/连桥）：顶面统一朝上、立面朝轴心，
        # 同样消除高密度下平顶在 x/y 法线之间随机跳变的棋盘格。
        rest = core_hit & ~analytic
        rest_top = rest & (frame.face == 2)
        rest_side = rest & (frame.face != 2)
        normal[rest_top] = (0, 0, 1)
        normal[rest_side] = radial[rest_side]
        # 4x: 解析球面/底座/柱子是光滑凸面，统一丢弃体素阶梯自遮挡
        light = shade(normal, np.zeros_like(frame.shadow), lighting.pearl)
    else:
        light = shade(normal, frame.shadow, lighting.pearl)
    paint=mat.copy()
    if ZOOM == 1:
        for region,phi,lat in pearl_regions:
            # Surface-attached diagonal panel joints and narrow window mullions.
            phase1=(phi*8/math.pi+lat*7/math.pi)%1
            phase2=(phi*8/math.pi-lat*7/math.pi)%1
            seam=region&(mat==2)&((phase1<.10)|(phase2<.10))
            light[seam]+= .12
            mullion=region&(mat==3)&((phi*14/math.pi)%1<.14)
            paint[mullion]=6; light[mullion]=.70
    else:
        # 4x 特调：球面用稀疏、等角的经纬板缝表达曲率，线宽约 1px，
        # 低对比压暗，避免旧 1x 哈希拼缝在 4x 放大成满屏噪点。
        for region,phi,lat in pearl_regions:
            fm=(phi*12/math.pi)%1
            dm=np.minimum(fm,1-fm)
            fl=((lat*180/math.pi+90)/10)%1
            dl=np.minimum(fl,1-fl)
            glass_panel=region&(mat==2)&((dm<.065)|(dl<.085))
            band_panel=region&(mat==3)&(dm<.09)
            light[glass_panel]*=0.85
            light[band_panel]*=0.80
    # Small pixel clusters on foliage; no generic image-wide noise.
    grain=((xyz[:,:,0]*17+xyz[:,:,1]*29+xyz[:,:,2]*11)%13-6)/65
    leaf=(mat==4)|(mat==7)
    light[leaf]+=grain[leaf]
    lamp=mat==10
    light[lamp]=1
    # Deliberate material-specific TTD ramps.
    ramps={1:[3,5,7,9,11,13,14],2:[40,42,43,44,45,46,48],
           3:[1,16,17,18,19,20],4:[88,89,90,91,92,93],
           5:[4,5,6,7,8,9,10],6:[16,17,18,19,20,21,22,23],
           7:[88,89,90,91,92,93,94],8:[32,33,34,35,36,37],
           9:[40,41,42,43,44],10:[13],11:[32,33,34,35]}
    building = indexed(paint, light, hit, ramps)
    gshadow = frame.gshadow
    pattern=(((gi//2)*17+(gj//2)*31)%19-9)/240
    glight=np.full((H,W),.72)+pattern
    glight[(gmat==7)|(gmat==4)]=.58+pattern[(gmat==7)|(gmat==4)]*2
    glight[gshadow]-=lighting.ground_darkening
    ground=indexed(gmat,glight,gm,ramps)
    paved = gm & ((gmat==5)|(gmat==8))
    ground[paved] = paving(gx,gy,gshadow,shadow_colors=lighting.paving_shadow)[paved]
    return finish(frame, ground, building)
