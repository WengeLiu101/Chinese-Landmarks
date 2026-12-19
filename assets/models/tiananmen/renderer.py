"""Tiananmen roof/river adapter; shared projection, lighting and shadow pipeline."""
from pathlib import Path
import json
import numpy as np
from render_core import trace_model, shade, finish, DEFAULT_SCENE
from plaza_material import DENSITY, ZOOM, SCALE, paving, px
from render_core import indexed as index_material
RAMPS={1:[4,5,6,7,8,9,10,11],2:[178,179,180,181,162,163,164],
 3:[60,61,62,63,64,65,66,67],4:[178,179,180,181,162,163],
 5:[96,97,98,99,100,101,102],6:[1,2,3,4],7:[154,155,156,157,158,159,160],
 8:[88,89,90,91,92,93,94],9:[88,89,90,91,92,93],10:[32,33,34,35,36],
 11:[7,8,9,10,11,12,13,14],12:[114,115,116,117,118,120,121],13:[16,17,18,19,20],
 14:[212,212,212,212],15:[114,115,116,117]}

def indexed(material, light, mask):
 out = index_material(material, light, mask, RAMPS)
 # Material ids >= 16 are direct palette indices (e.g. the 53x68 quantised
 # Mao portrait), bypassing lighting/shading remaps.
 direct = mask & (material >= 16)
 if direct.any():
  out[direct] = material[direct]
 return out
ROOT=Path(__file__).resolve().parent
W,H=px(416,288)

def render(model,view, *, lighting=DEFAULT_SCENE):
 nx = model.shape[view % 2]
 origin = (round(nx * SCALE) + px(16), px(48))
 frame = trace_model(model, view, (W, H), origin)
 point, xyz, hit, mat = frame.point, frame.xyz, frame.hit, frame.mat
 face, normal = frame.face, frame.normal
 gx, gy, gm = frame.gx, frame.gy, frame.gm
 gi, gj, gmat = frame.gi, frame.gj, frame.gmat
 # Surface patterns remain attached to the model when rotated.
 x,y,z=point[:,:,0].copy(),point[:,:,1].copy(),point[:,:,2]
 # frame.point 是逻辑单位，镜像轴也要用逻辑尺寸
 if view==1: x,y=y,model.shape[1]/DENSITY-x
 elif view==2: x,y=model.shape[0]/DENSITY-x,model.shape[1]/DENSITY-y
 elif view==3: x,y=model.shape[0]/DENSITY-y,x
 # Map surfaces back through the uniform model transform for roof normals.
 x,y,z=(x-4)/1.3,(y-2)/1.3,z/1.3
 roofdefs=json.loads((ROOT/'geometry.json').read_text())['roofs']
 roofmask=np.zeros((H,W),bool)
 roof_masks=[]
 for roof in roofdefs:
  cx,cy,hx,hy,base,rise,ridge=(roof[k] for k in ['cx','cy','hx','hy','base','rise','ridge'])
  dx=x-cx-.5; dy=y-cy-.5
  m=hit&(mat==3)&(abs(dx)<=hx+1)&(abs(dy)<=hy+1)&(z>=base)&(z<=base+rise+1)
  roofmask|=m; roof_masks.append(m)
  slopey=1.45*rise/hy*np.maximum(0,1-abs(dy)/hy)**.45*np.sign(dy)
  slopex=rise/max(1,hx-ridge)*np.sign(dx)
  side=(abs(dx)>ridge+2)&((abs(dx)-ridge)/(hx-ridge)>abs(dy)/hy)
  n=np.stack([np.where(side,slopex,0),np.where(side,0,slopey),np.ones((H,W))],axis=2)
  for _ in range(view): n=np.stack([-n[:,:,1],n[:,:,0],n[:,:,2]],axis=2)
  n/=np.linalg.norm(n,axis=2)[:,:,None]; normal[m]=n[m]
 if ZOOM > 1:
  # 4x 特调：trace_model 的体素 hit 坐标在斜屋面上有亚体素锯齿，
  # 直接用来做瓦垄/法线会得到波浪点阵。先对屋面内坐标做屏蔽高斯平滑
  # （只平滑坐标，不改变屋顶遮罩/轮廓），再算解析法线与瓦垄相位。
  from scipy.ndimage import gaussian_filter
  sig = 0.30 * ZOOM
  def _smooth_masked(a, mask, sigma):
   w = gaussian_filter(mask.astype(np.float32), sigma)
   v = gaussian_filter(np.where(mask, a, 0).astype(np.float32), sigma)
   return v / np.maximum(w, 1e-6)
  # x - z、y - z 是屏幕栅格的线性函数（射线方向不变量，不含体素锯齿）；
  # 只把高度 z 做较强平滑（抹掉 _roof_ribs 的 1 体素凸起波纹），再拼回世界坐标。
  sig_z = 0.60 * ZOOM
  zs = _smooth_masked(z, roofmask, sig_z)
  ax = x - z
  ay = y - z
  xs = zs + ax
  ys = zs + ay
  roof_side = np.zeros((H,W),bool)
  for roof, m in zip(roofdefs, roof_masks):
   cx,cy,hx,hy,base,rise,ridge=(roof[k] for k in ['cx','cy','hx','hy','base','rise','ridge'])
   dx=xs-cx-.5; dy=ys-cy-.5
   slopey=1.45*rise/hy*np.maximum(0,1-abs(dy)/hy)**.45*np.sign(dy)
   slopex=rise/max(1,hx-ridge)*np.sign(dx)
   side=(abs(dx)>ridge+2)&((abs(dx)-ridge)/(hx-ridge)>abs(dy)/hy)
   roof_side |= side & m
   n=np.stack([np.where(side,slopex,0),np.where(side,0,slopey),np.ones((H,W))],axis=2)
   for _ in range(view): n=np.stack([-n[:,:,1],n[:,:,0],n[:,:,2]],axis=2)
   n/=np.linalg.norm(n,axis=2)[:,:,None]; normal[m]=n[m]
 # 4x: 屋面/看台凸面清除体素阶梯自遮挡点噪（保留其它部位的真实投影阴影）
 shadow = frame.shadow
 if ZOOM > 1:
  shadow = frame.shadow.copy()
  shadow[roofmask] = False
 light = shade(normal, shadow, lighting.standard)
 paint = mat.copy()
 if ZOOM > 1:
  # 看台（2026-12-18 校准包围盒，geometry.json: x 5..51 / 188..234, y 35..71, z 1..20）：
  # 旧版只覆盖一座看台的一角，另一座保留 1x 灰白棋盘麻点。
  # 4x 统一成 m11 灰台阶 + m2 红座席；灰台阶用解析上法线并清除体素自遮挡。
  stand = hit & (((x > 5) & (x < 51)) | ((x > 188) & (x < 234))) & (y > 35) & (y < 71) & (z > 1) & (z < 20)
  if stand.any():
   shadow[stand] = False
   grey = stand & ((mat == 1) | (mat == 7) | (mat == 11))
   seat = stand & ((mat == 2) | (mat == 4))
   paint[grey] = 11
   paint[seat] = 2
   normal[grey] = (0, 0, 1)
   light[stand] = shade(normal, shadow, lighting.standard)[stand]
   light[seat & (normal[:,:,2] > .5)] += .05
  # 4x 专属：瓦垄每 1 个模型单位一条（约 6 px），0.30 占空、0.08 对比；
  # 原 %3 间距在 4x 下约 19 px，像粗带子而不是瓦垄。1x 保持原样。
  # 4x 瓦垄：1 模型单位一条，0.30 占空 0.08 对比；坐标用屏幕栅格线性不变量
  # x-z / y-z（正坡用 x-z，歇山侧坡用 y-z），得到笔直的屋脊向瓦垄，
  # 不再被屋面体素台阶的 z 起伏扭曲成波浪；边缘 0.10 单位软过渡做抗锯齿。
  ax = x - z
  ay = y - z
  ribcoord = np.where(roof_side, ay, ax)
  phase = ribcoord - np.floor(ribcoord)
  aa = 0.10
  cov = np.where(phase < 0.30, np.clip(np.minimum(phase, 0.30 - phase) / aa, 0, 1), 0)
  light[roofmask] -= 0.08 * cov[roofmask]
  # 城台女儿墙的望柱：正面（法线沿 y）按 x、侧面按 y，每 2 个模型单位一根
  parapet = hit & (mat == 11) & (z >= 22.6) & (z <= 25.2)
  if parapet.any():
   u = np.where(np.abs(normal[:,:,0]) > .5, y, x)
   light[parapet & ((u / 1.538) % 2.0 < .35)] -= .10
 else:
  ribs=(np.floor(x).astype(int)%3==0)
  light[roofmask&ribs]-=.10
 leaf=(mat==8)|(mat==9)
 grain=((xyz[:,:,0]*17+xyz[:,:,1]*29+xyz[:,:,2]*11)%13-6)/75
 light[leaf]+=grain[leaf]
 building=indexed(paint,light,hit)
 gshadow = frame.gshadow
 pattern=(((gi//2)*17+(gj//2)*31)%19-9)/1000
 glight=np.full((H,W),.73)+pattern
 joints=(gj%6==0)|((gi+(gj//6%2)*4)%9==0)
 glight[joints&(gmat==1)]-=.08
 water=gmat==7
 if ZOOM > 1:
  # 4x 金水河：沿解析河道曲线的平滑水光（连续坐标，替代 1x 的整格 ripple）。
  # 河岸线在 4x 模型里已用解析曲线重画；这里高光也跟随曲线，消除方格块感。
  yc = 114.5 + 10.0 * ((gx - 160.0) / 156.0) ** 2
  dy = gy - yc
  glint = np.exp(-((np.abs(dy) - 6.4) / 1.15) ** 2) * (0.55 + 0.45 * np.sin(gx * 0.55 + dy * 0.35))
  glight[water] = .56 + pattern[water] * 2 + .15 * glint[water]
 else:
  glight[water]=.57+pattern[water]*2
  ripple=water&((gi+gj*5)%23<3); glight[ripple]+=.16
 glight[gshadow]-=lighting.ground_darkening
 ground=indexed(gmat,glight,gm)
 paved=gm&(gmat==1)
 ground[paved]=paving(gx,gy,gshadow,shadow_colors=lighting.paving_shadow)[paved]
 return finish(frame, ground, building)
