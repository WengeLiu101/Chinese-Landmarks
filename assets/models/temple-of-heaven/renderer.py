"""Temple roof/terrace adapter; shared projection, lighting and shadow pipeline."""
from pathlib import Path
import json
import numpy as np
from render_core import trace_model, shade, finish, DEFAULT_SCENE
from plaza_material import SCALE, ZOOM, paving, px
from render_core import indexed as index_material
RAMPS={1:[6,7,8,9,10,11,12],2:[178,179,180,181,162,163],
       3:[61,62,63,64,65,66,67],4:[178,179,180,181,162],
       5:[96,97,98,99,100,101],6:[1,2,3,4],7:[10,11,12,13,14,15],
       8:[144,145,146,147],9:[114,115,116,117,118,120,121],10:[16,17,18,19,20],11:[6,7,8,9,10,11,12]}

def indexed(material, light, mask):
 return index_material(material, light, mask, RAMPS)
ROOT=Path(__file__).resolve().parent
W,H=px(160,192)

def render(model,view, *, lighting=DEFAULT_SCENE):
 nx = model.shape[view % 2]
 origin = (round(nx * SCALE) + px(16), px(64))
 frame = trace_model(model, view, (W, H), origin)
 point, xyz, hit, mat = frame.point, frame.xyz, frame.hit, frame.mat
 face, normal = frame.face, frame.normal
 gx, gy, gm = frame.gx, frame.gy, frame.gm
 gi, gj, gmat = frame.gi, frame.gj, frame.gmat
 # Surface patterns remain attached to the model when rotated.
 x,y,z=point[:,:,0].copy(),point[:,:,1].copy(),point[:,:,2]
 if view==1: x,y=y,80-x
 elif view==2: x,y=80-x,80-y
 elif view==3: x,y=80-y,x
 # Undo the uniform scale after undoing rotation, for original surface normals.
 x,y,z=80.5+(x-40)/1.3,75.5+(y-40)/1.3,z/1.3
 roofmask=np.zeros((H,W),bool)
 dx=x-80.5; dy=y-75.5; radius=np.hypot(dx,dy)
 for roof in json.loads((ROOT/'geometry.json').read_text())['roofs']:
  outer,inner,base,rise=(roof[k] for k in ['outer','inner','base','rise'])
  m=hit&(mat==8)&(z>=base)&(z<=base+rise+1)
  roofmask|=m
  slope=1.45*rise/(outer-inner)*np.clip((outer-radius)/(outer-inner),0,1)**.45
  n=np.stack([slope*dx/np.maximum(radius,1),slope*dy/np.maximum(radius,1),np.ones((H,W))],axis=2)
  for _ in range(view): n=np.stack([-n[:,:,1],n[:,:,0],n[:,:,2]],axis=2)
  n/=np.linalg.norm(n,axis=2)[:,:,None]; normal[m]=n[m]
 # Smooth the circular terrace risers, leaving posts and stairs crisp.
 for terrace in json.loads((ROOT/'geometry.json').read_text())['terraces']:
  rr,base,top=(terrace[k] for k in ['radius','base','riser_top'])
  m=hit&(mat==11)&(face!=2)&(z>=base)&(z<top+1)&(abs(radius-rr)<1.5)
  n=np.stack([dx/np.maximum(radius,1),dy/np.maximum(radius,1),np.zeros((H,W))],axis=2)
  for _ in range(view): n=np.stack([-n[:,:,1],n[:,:,0],n[:,:,2]],axis=2)
  normal[m]=n[m]
 # 4x: 屋面/汉白玉台基是光滑凸面，忽略体素阶梯自遮挡（会变成满屏点状假阴影）
 shadow = frame.shadow
 terrace_zone = hit & (z >= .5) & (z < 17.2) & np.isin(mat, (1, 7, 11))
 if ZOOM > 1:
  shadow = frame.shadow.copy()
  shadow[roofmask | terrace_zone] = False
 light = shade(normal, shadow, lighting.standard)
 # Pale stone receives reflected light; keep thin rail shadows one shade apart.
 marble=mat==7
 light[marble]=shade(normal,shadow,lighting.pale_stone)[marble]
 paint = mat.copy()
 if ZOOM > 1:
  # 4x 汉白玉台基特调（2026-12-17）：
  # 台基是解析同心圆台 + 栏杆环；不再依赖 trace_model 的体素 face：
  #  - 水平台面/栏杆顶面：z 落在实测高度带内 → 法线 (0,0,1)
  #  - 其余台基表面（栏板/望柱/须弥座立面）：解析径向法线
  # 这消除了高密度采样下平面被随机判成 x/y/z 面的棋盘麻点。
  top_heights = (12.95, 14.48, 9.10, 9.87, 4.48, 6.02)
  topface = np.zeros((H, W), bool)
  for h in top_heights:
   topface |= (np.abs(z - h) < 0.18)
  topface &= terrace_zone
  side = terrace_zone & ~topface
  radial = np.stack([dx / np.maximum(radius, .5), dy / np.maximum(radius, .5), np.zeros((H, W))], axis=2)
  for _ in range(view):
   radial = np.stack([-radial[:, :, 1], radial[:, :, 0], radial[:, :, 2]], axis=2)
  normal[topface] = (0, 0, 1)
  # 只把三圈真实栏杆/须弥座立面标成径向法线；其余 side 像素（楼梯踏面等）仍按水平面处理，
  # 否则 1x 体素化的台阶面会被画成一团团灰斑。
  ring_masks = []
  for rr, zb, zt in ((20.0, 12.8, 14.6), (24.45, 9.0, 10.0), (28.45, 4.4, 6.1)):
   ring_masks.append(side & (np.abs(radius - rr) < 1.05) & (z >= zb) & (z <= zt))
  ring_side = np.zeros((H, W), bool)
  for m in ring_masks:
   ring_side |= m
  other_side = side & ~ring_side
  normal[other_side] = (0, 0, 1)
  normal[ring_side] = radial[ring_side]
  # 统一白石材 m7 + 干净的解析光：水平面白，立面按径向受光
  paint[terrace_zone] = 7
  light[terrace_zone] = shade(normal, shadow, lighting.pale_stone)[terrace_zone]
  # 4x 逐根重建汉白玉栏杆：每 9° 一根望柱（3° 宽，屏幕约 3px），
  # 柱间栏板退到暗部一档（浅灰石，屏幕上能逐根分辨），望柱保持白石高光；
  # 栏板顶面与望柱顶面同步做明暗交替，柱脚投一圈柔和暗影。
  ang = np.degrees(np.arctan2(dy, dx))
  post = ((ang % 9.0) < 3.0)
  spec = ((20.0, 12.8, 14.6), (24.45, 9.0, 10.0), (28.45, 4.4, 6.1))
  for (rr, zb, zt) in spec:
   topm = topface & (np.abs(radius - rr) < 0.95) & (np.abs(z - zt) < 0.20)
   light[topm & ~post] = np.clip(light[topm & ~post] - 0.42, 0, 1)
   light[topm & post] = np.clip(light[topm & post] + 0.04, 0, 1)
   soften = topface & (np.abs(radius - (rr - 0.95)) < 0.38) & (np.abs(z - zb) < 0.55)
   light[soften] -= 0.035
  for m, (rr, zb, zt) in zip(ring_masks, spec):
   # 栏板（柱间）退后一档，望柱保持白石高光
   light[m & ~post] = np.clip(light[m & ~post] * 0.42, 0, 1)
   light[m & post] = np.clip(light[m & post] * 1.04, 0, 1)
   rail = m & (z >= zt - 0.34) & ~post
   light[rail] = np.clip(light[rail] - 0.08, 0, 1)
  # 窗带竖棂：金/绿窗面按角度加一道竖框，补 1x 窗格放大后的块状感
  win = hit & ((mat == 3) | (mat == 4) | (mat == 5)) & (face != 2)
  light[win & ((ang % 3.6) < 0.55)] -= .12
  # 檐下椽头：绿的檐底按角度画一排短椽（每 1.5°，0.5° 宽）
  eave = hit & (mat == 5) & (face != 2)
  light[eave & ((ang % 1.5) < 0.5)] -= .10
 # Radial tile ribs follow the architecture through all four rotations.
 phase=np.arctan2(dy,dx)*36/(2*np.pi)
 ribs=(phase-np.floor(phase))<.18
 light[roofmask&ribs]-=.14
 light[roofmask&(np.floor(radius).astype(int)%4==0)]-=.025
 building=indexed(paint,light,hit)
 gshadow = frame.gshadow
 ground=np.where(gm,paving(gi,gj,gshadow,shadow_colors=lighting.paving_shadow),0).astype(np.uint8)
 return finish(frame, ground, building)

