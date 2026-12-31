#!/usr/bin/env python3
"""Texturen fuer Mario Highway / Mario Beach: Schilder, Bogen, Banner, Fels, Gras, Sand, Wasser und Himmel werden aus dem
Video entzerrt, einfache Flaechen (Banden, Holz, Tunnel ...) gezeichnet. Aufruf: make_textures.py <video.mp4> <ausgabe>"""
import sys, subprocess, io, math, functools
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates, binary_fill_holes, binary_closing, label, zoom
from scipy.optimize import least_squares
VIDEO,OUT=sys.argv[1:3]
@functools.lru_cache(None)
def frame(t):
    b=subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',VIDEO,'-frames:v','1','-f','image2pipe','-c:v','png','-'],capture_output=True).stdout
    return np.asarray(Image.open(io.BytesIO(b)).convert('RGB')).astype(float)
def samp(t,X,Y): f=frame(t); return np.stack([map_coordinates(f[...,c],[Y,X],order=1,mode='nearest') for c in range(3)],-1)
def shrink(a,w,h): return np.asarray(Image.fromarray(np.clip(a,0,255).astype('uint8')).resize((w,h),Image.LANCZOS)).astype(float)
def quad(t,q,w,h,ss=3):
    """perspektivisch entzerren; q = links oben, rechts oben, rechts unten, links unten (Videopixel)"""
    src=[(0,0),(1,0),(1,1),(0,1)]; A=[];b=[]
    for (u,v),(x,y) in zip(src,q): A+=[[u,v,1,0,0,0,-u*x,-v*x],[0,0,0,u,v,1,-u*y,-v*y]]; b+=[x,y]
    H=np.append(np.linalg.solve(np.array(A,float),np.array(b,float)),1).reshape(3,3)
    v,u=np.mgrid[0:h*ss,0:w*ss]; u=(u+.5)/(w*ss); v=(v+.5)/(h*ss); P=np.stack([u,v,u*0+1],-1)@H.T; return shrink(samp(t,P[...,0]/P[...,2],P[...,1]/P[...,2]),w,h)
def unwrap(t,top,bot,w,h,ss=3):
    """Band zwischen zwei Linienzuegen gerade ziehen"""
    from scipy.interpolate import CubicSpline
    def curve(p):
        p=np.array(p,float); d=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; return CubicSpline(d/d[-1],p)(np.linspace(0,1,w*ss))
    a,b=curve(top),curve(bot); v=((np.arange(h*ss)+.5)/(h*ss))[:,None,None]; P=a[None]*(1-v)+b[None]*v; return shrink(samp(t,P[...,0],P[...,1]),w,h)
def flatten(a,sig,mean=None,k=1.):
    low=np.stack([gaussian_filter(a[...,c],sig,mode='reflect') for c in range(3)],-1); m=a.reshape(-1,3).mean(0) if mean is None else np.array(mean,float); return np.clip(m*(1+(a/np.maximum(low,4)-1)*k),0,255)
def tile(a,f=.25,axes=(0,1)):
    h,w=a.shape[:2]
    for ax in axes:
        a=np.moveaxis(a,ax,0); n=a.shape[0]; o=int(n*f); m=n-o; k=np.linspace(0,1,o); k=(k*k*(3-2*k))[:,None,None]; c=a[:m].copy(); c[:o]=a[m:]*(1-k)+a[:o]*k; a=np.moveaxis(c,0,ax)
    return shrink(a,w,h)
def crop(t,x0,y0,x1,y1,w=256,h=256): return shrink(frame(t)[y0:y1,x0:x1],w,h)
def noise(h,w,sc,seed):
    r=np.random.default_rng(seed); o=np.zeros((h,w))
    for sy,sx,a in sc: n=gaussian_filter(r.standard_normal((h,w)),(sy,sx),mode='wrap'); o+=a*(n-n.mean())/n.std()
    return o
def save(n,a,alpha=None):
    a=np.clip(a,0,255).astype('uint8'); a=a if alpha is None else np.dstack([a[...,:3],np.clip(alpha,0,255).astype('uint8')]); Image.fromarray(a).save(f'{OUT}/{n}.png')
def bright(a,g=1.,s=1.): m=a.mean(-1,keepdims=True); return np.clip((m+(a-m)*s)*g,0,255)
S=4
def draw(w,h,fn,bg=(255,255,255),mode='RGB'):
    im=Image.new(mode,(w*S,h*S),bg); fn(ImageDraw.Draw(im)); return np.asarray(im.resize((w,h),Image.LANCZOS)).astype(float)
P=lambda *p:[(x*S,y*S) for x,y in p]

# ------------------------------------------------ Flaechen aus dem Video
co=tile(flatten(crop(17.6,60,705,330,785),40,(176,178,176),1.25)); co+=noise(256,256,[(30,3,4),(60,8,5)],4)[...,None]
for i in(0,1): co[i]*=.72; co[128+i]*=.80
save('road',co)
save('grass',bright(tile(flatten(crop(6,1500,250,1860,470),45,(44,150,26),1.2)),1.12,1.05))
save('sand',tile(flatten(crop(6,1450,650,1880,780),40,(226,222,192),1.1)))
c=quad(6,[(1420,492),(1900,506),(1900,598),(1420,604)],256,128); save('cliff',bright(tile(c,.3,(1,)),1.08,1.1))
save('volcano',bright(tile(flatten(crop(4.5,270,30,470,165),60,None,1.2),.3,(1,)),1.1,1.1))
w=tile(flatten(crop(12,1490,690,1790,820),40,(98,176,200),1.5)); w=w+np.clip(noise(256,256,[(5,9,1),(2.5,5,.8)],8)-1.1,0,2)[...,None]*60; save('water',w)
# Himmel: Wolkenpanorama der Startkamera, waagerecht nahtlos
sk=frame(10.3)[0:392,300:1919]; sk=sk[:,:]; n=300; k=np.linspace(0,1,n)[None,:,None]; m=sk.shape[1]-n; s=sk[:,:m].copy(); s[:,:n]=sk[:,m:]*(1-k)+sk[:,:n]*k
s=shrink(s,512,200); top=np.array([44,104,214.]); up=np.repeat(s[:1],56,0); t=np.linspace(1,0,56)[:,None,None]**.8; up=np.stack([gaussian_filter(up[...,i],(0,18),mode='wrap') for i in range(3)],-1)*(1-t)+top*t; sky=np.concatenate([up,s]); hz=np.linspace(0,1,34)[:,None,None]**1.5; sky[-34:]=sky[-34:]*(1-hz)+np.array([122,188,212])*hz; save('sky',sky)

# ------------------------------------------------ Schilder
save('s_mario',quad(18.1,[(405,52),(1140,24),(1140,407),(418,420)],256,128))
save('s_toad',quad(18.3,[(900,54),(1392,117),(1384,392),(890,396)],256,128))
save('s_peach',quad(18.0,[(2,158),(476,116),(478,434),(2,444)],256,128))
save('s_yoshi',quad(44.3,[(1164,98),(1443,61),(1416,362),(1160,304)],256,128))
save('s_pac',quad(45,[(1336,38),(1852,8),(1828,330),(1316,278)],256,128))
save('s_ghost',quad(77.2,[(1081,82),(1342,4),(1304,420),(1073,317)],256,128))
save('s_dk',quad(45,[(1050,106),(1260,84),(1248,286),(1038,272)],256,128))
save('s_wario',quad(45.5,[(1097,118),(1430,56),(1400,314),(1093,284)],256,128))
save('board',np.clip(bright(quad(30.2,[(618,104),(878,128),(876,282),(616,264)],256,128),1.08,1.2),0,255))

# ------------------------------------------------ Bogen MARIO KART: Kreisring aus dem Bild herausgerechnet
OUTR=[(33,650),(50,560),(80,480),(125,405),(180,335),(320,190),(420,125),(620,62),(700,52),(780,50),(860,55),(950,68),(1040,90),(1130,130),(1200,175),(1310,300),(1350,370),(1385,450),(1405,530)]
INR=[(300,620),(325,540),(365,460),(420,385),(490,325),(560,285),(640,255),(700,245),(780,240),(860,243),(940,255),(1010,275),(1080,310),(1140,355),(1190,410),(1230,470),(1258,540)]
def prj(H,p): q=np.c_[np.array(p,float)/1000,np.ones(len(p))]@np.append(H,1).reshape(3,3).T; return q[:,:2]/q[:,2:]
def res(z):
    o,i=prj(z[:8],OUTR),prj(z[:8],INR); r=[np.where(o[:,1]>0,np.hypot(*o.T),np.abs(o[:,0]))-1,np.where(i[:,1]>0,np.hypot(*i.T),np.abs(i[:,0]))-z[8]]
    a=prj(z[:8],[(170,598),(1340,527),(28,730),(1412,617),(285,718),(1279,640)]); r.append(2*np.array([a[0,0]+a[1,0],a[0,1]-a[1,1],a[2,0]+1,a[3,0]-1,a[2,1]-a[3,1],a[4,1]-a[2,1],a[5,1]-a[3,1]])); return np.concatenate(r)
z=least_squares(res,[1.4,0,-1,0,-1.4,.75,0,0,.75],max_nfev=4000); print('Bogen: Restfehler %.4f, Radienverhaeltnis %.3f'%(np.abs(z.fun).max(),z.x[8]))
Hi=np.linalg.inv(np.append(z.x[:8],1).reshape(3,3)); r0=z.x[8]; leg=-prj(z.x[:8],[(28,790)])[0,1]; print('Beinlaenge',round(leg,3))
W,Hh=1024,128; tot=math.pi*(1+r0)/2+2*leg; ss=2; a=(np.arange(W*ss)+.5)/(W*ss)*tot; b=1-(np.arange(Hh*ss)+.5)/(Hh*ss); rr=(r0+(1-r0)*b)[:,None]*np.ones(W*ss); L1=math.pi*(1+r0)/2
th=math.pi-np.clip((a-leg)/L1,0,1)*math.pi; yy=np.where(a<leg,-(leg-a),np.where(a>leg+L1,-(a-leg-L1),0)); X=rr*np.cos(th); Y=rr*np.sin(th)+yy; q=np.stack([X,Y,X*0+1],-1)@Hi.T
ar=shrink(samp(12,q[...,0]/q[...,2]*1000,q[...,1]/q[...,2]*1000),W,Hh); save('arch',ar)
open(f'{OUT}/arch.txt','w').write('%.4f %.4f\n'%(r0,leg))
save('tunnel',unwrap(40.6,[(596,130),(640,103),(690,72),(740,50),(800,37),(850,34),(920,45),(990,75),(1060,122),(1138,196)],[(625,198),(670,164),(720,138),(780,121),(850,118),(910,124),(970,144),(1020,173),(1060,205),(1101,250)],512,64))
hl=unwrap(4.5,[(20,166),(130,190),(260,225),(400,268),(520,302),(640,322),(790,338)],[(20,300),(130,330),(260,362),(400,395),(520,405),(640,412),(790,436)],512,128)
mn=hl.min(-1); red=(hl[...,0]>200)&(hl[...,2]>70)&(hl[...,1]<150); mk=(mn>150)|red; mk=binary_fill_holes(binary_closing(mk,iterations=2)); lb,nn=label(mk); 
for i in range(1,nn+1):
    if (lb==i).sum()<700: mk[lb==i]=0
save('hill',np.where(mk[...,None],hl,(250,240,235)),mk*255.)
save('totem',unwrap(8.5,[(1484,85),(1450,300),(1408,500),(1372,690),(1350,800)],[(1600,70),(1552,300),(1492,505),(1448,690),(1410,800)],256,64).transpose(1,0,2)[:, :,:])

# ------------------------------------------------ gezeichnete Flaechen
def brush(a,sd,amp=5,sc=((2,18,1),(5,40,1))): return a+noise(*a.shape[:2],sc,sd)[...,None]*amp
g=np.zeros((256,256,3)); g[:]=(22,168,146); g[128:]=(14,132,120); save('green',brush(g,1,4))
def curb(d): d.rectangle([0,0,128*S,64*S],fill=(226,226,222)); d.rectangle([0,0,64*S,64*S],fill=(206,44,44)); d.rectangle([0,0,1*S,64*S],fill=(130,20,20)); d.rectangle([64*S,0,65*S,64*S],fill=(150,150,150))
save('curb',brush(draw(128,64,curb),2,6))
save('barrier',quad(18.6,[(317,434),(645,423),(645,487),(317,522)],128,64))
def ch(fg,bg,edge):
    def f(d):
        d.rectangle([0,0,128*S,64*S],fill=bg)
        for x in(0,64): d.polygon(P((x+14,8),(x+30,8),(x+52,32),(x+30,56),(x+14,56),(x+36,32)),fill=fg)
        d.rectangle([0,0,128*S,5*S],fill=edge); d.rectangle([0,60*S,128*S,64*S],fill=edge)
    return f
save('bred',brush(draw(128,64,ch((240,238,234),(214,34,34),(246,244,240))),3,5))
def bl(d):
    d.rectangle([0,0,128*S,64*S],fill=(28,40,196)); 
    for i in range(4): d.rectangle([(i*32)*S,(8 if i%2 else 30)*S,(i*32+32)*S,(30 if i%2 else 52)*S],fill=(58,78,222))
    d.rectangle([0,0,128*S,7*S],fill=(74,96,236)); d.rectangle([0,56*S,128*S,64*S],fill=(236,236,240))
save('bblue',brush(draw(128,64,bl),4,5))
def pl(d):
    r=np.random.default_rng(5); y=0
    for i in range(8):
        c=np.array([(196,128,52),(178,108,40),(214,150,66),(160,92,34)][i%4]); d.rectangle([0,i*32*S,256*S,(i*32+32)*S],fill=tuple(int(v) for v in c)); d.rectangle([0,i*32*S,256*S,(i*32+2)*S],fill=(84,44,14))
        for k in range(9): yy=(i*32+4+r.random()*26)*S; x0=r.random()*200*S; d.line([(x0,yy),(x0+(30+r.random()*90)*S,yy+r.normal()*3*S)],fill=tuple(int(v*.82) for v in c),width=S)
        x=(40+r.random()*170)*S; d.rectangle([x,i*32*S,x+2*S,(i*32+32)*S],fill=(96,52,18))
w=draw(256,256,pl); sun=np.clip(noise(256,256,[(26,34,1),(12,16,.5)],12),-1.2,1.6)[...,None]; save('wood',brush(w*(1+.22*sun),6,5))
tr=np.zeros((256,256,3)); tr[:]=(30,30,92); tr+=noise(256,256,[(2,30,4),(20,60,5)],7)[...,None]; yy,xx=np.mgrid[0:256,0:256]
gl=np.exp(-(((xx-128)/30.)**2+((yy-128)/46.)**2)*1.2); st=.75+.25*np.sin(yy/5.); tr=tr+gl[...,None]*st[...,None]*np.array([150,190,120]); save('troad',tr)
def ta(d):
    for y in range(64): t=y/64; d.rectangle([0,y*S,128*S,(y+1)*S],fill=tuple(int(a*(1-t)+b*t) for a,b in zip((16,24,130),(34,92,214))))
    d.polygon(P((40,4),(58,4),(88,32),(58,60),(40,60),(70,32)),fill=(248,226,236)); d.polygon(P((34,60),(48,60),(74,34),(66,28)),fill=(150,210,250))
save('tarrow',brush(draw(128,64,ta),8,4))
tc=np.zeros((128,128,3)); tc[:]=(34,34,78); tc+=noise(128,128,[(2,30,5)],9)[...,None]; tc[60:68,34:94]=(236,244,220); tc[56:60,34:94]=(90,96,120); save('tceil',tc)
# herabhaengendes Gras mit Blumen (Freistellung)
gr=np.asarray(Image.open(f'{OUT}/grass.png')).astype(float); h_=np.concatenate([gr[:64],gr[:64]],1)[:, :256]; yy,xx=np.mgrid[0:64,0:256]; edge=34+noise(1,256,[(.01,2,9),(.01,7,7)],10)[0]; al=yy<edge[None]
rg=np.random.default_rng(3); im=Image.fromarray(np.dstack([h_*1.1,al*255]).clip(0,255).astype('uint8'),'RGBA').resize((1024,256),Image.LANCZOS); d=ImageDraw.Draw(im)
for i in range(13):
    x=(i+.5)*256/13*4; y=rg.uniform(60,190); r=rg.uniform(15,24); c=[(236,44,44),(250,220,40),(255,250,245)][i%3]
    for k in range(5): a=k*1.257; d.ellipse([x+r*.8*math.cos(a)-r*.6,y+r*.8*math.sin(a)-r*.6,x+r*.8*math.cos(a)+r*.6,y+r*.8*math.sin(a)+r*.6],fill=c+(255,))
    d.ellipse([x-6,y-6,x+6,y+6],fill=(255,190,30,255))
v=np.asarray(im.resize((256,64),Image.LANCZOS)).copy(); v[v[...,3]<128,:3]=(40,140,28); save('vines',v[...,:3],np.where(v[...,3]>127,255,0))
# Palmwedel, Palmenwald (Freistellung)
def frond(d,x,y,a,L,w,c,dr):
    n=22; px,py,an=x,y,a; pts=[]
    for i in range(n): pts.append((px,py)); an+=dr/n; px+=L/n*math.cos(an); py+=L/n*math.sin(an)
    for i in range(2,n):
        (x0,y0),(x1,y1)=pts[i-1],pts[i]; t=i/n; ww=w*math.sin(math.pi*min(1,t*.95+.05))**.7; dx,dy=x1-x0,y1-y0; l=math.hypot(dx,dy)+1e-6; nx,ny=-dy/l,dx/l
        for sg in(1,-1):
            k=c if sg>0 else tuple(int(v*.74) for v in c); d.polygon([(x0,y0),(x1,y1),(x1+nx*sg*ww+dx*1.6,y1+ny*sg*ww+dy*1.6),(x0+nx*sg*ww*.75+dx*.9,y0+ny*sg*ww*.75+dy*.9)],fill=k+(255,))
    d.line(pts,fill=(150,230,110,255),width=max(2,int(w*.09)))
def palm(d,cx,cy,R,rg,n=11):
    for i in range(n):
        a=-math.pi/2+(i/(n-1)-.5)*3.5; s=1 if math.cos(a)>=0 else -1; g=rg.uniform(.78,1.12); frond(d,cx,cy,a,R*rg.uniform(.9,1.1),R*.20,tuple(int(min(255,v*g)) for v in(46,168,52)),s*rg.uniform(1.0,1.7))
def fin(im,w,h,n,bg=(30,110,34)): a=np.asarray(im.resize((w,h),Image.LANCZOS)).copy(); m=a[...,3]>110; a[~m,:3]=bg; save(n,a[...,:3],m*255.)
im=Image.new('RGBA',(1024,1024),(30,110,34,0)); d=ImageDraw.Draw(im); palm(d,512,430,430,np.random.default_rng(2)); 
for a in(-40,0,42): d.ellipse([512+a-26,430,512+a+26,484],fill=(120,72,26,255))
fin(im,256,256,'palm')
im=Image.new('RGBA',(2048,1024),(30,110,34,0)); d=ImageDraw.Draw(im); rg=np.random.default_rng(6)
d.rectangle([0,560,2048,1024],fill=(18,74,30,255))
for x in range(60,2048,170): t=rg.uniform(18,30); d.polygon([(x-t,1024),(x+t,1024),(x+t*.7+20,420),(x-t*.7+20,420)],fill=(118,70,30,255))
for lay,(y,n,R) in enumerate(((330,9,250),(560,10,230),(790,11,210),(930,11,170))):
    for i in range(n):
        x=(i+.5+rg.uniform(-.2,.2))*2048/n; yy_=y+rg.uniform(-60,60); s=rg.integers(1<<30)
        for o in(-2048,0,2048): palm(d,x+o,yy_,R,np.random.default_rng(s),9)
fin(im,512,256,'jungle')
def fl(d):
    d.rectangle([0,0,64*S,64*S],fill=(238,238,234)); [d.rectangle([x*32*S,y*32*S,(x*32+32)*S,(y*32+32)*S],fill=(16,16,18)) for x in(0,1) for y in(0,1) if (x+y)%2]
save('check',draw(64,64,fl))
def zp(d):
    d.rectangle([0,0,128*S,128*S],fill=(250,150,20)); d.rectangle([8*S,0,120*S,128*S],fill=(226,60,30))
    for y in(0,64): d.polygon(P((64,y+4),(112,y+36),(112,y+58),(64,y+28),(16,y+58),(16,y+36)),fill=(255,232,70)); d.polygon(P((64,y+11),(106,y+39),(106,y+48),(64,y+20),(22,y+48),(22,y+39)),fill=(255,252,205))
save('zipper',draw(128,128,zp))
def dr(d):
    d.rectangle([0,0,64*S,64*S],fill=(248,196,52)); d.ellipse(P((4,4),(60,60)),fill=(212,138,20)); d.ellipse(P((9,9),(55,55)),fill=(252,214,84)); d.ellipse(P((17,17),(47,47)),fill=(226,160,30)); d.ellipse(P((21,21),(43,43)),fill=(254,226,110))
save('drum',draw(64,64,dr))
def ro(d):
    d.rectangle([0,0,64*S,64*S],fill=(226,150,40)); [d.arc(P((x-10,y-8),(x+26,y+14)),20,160,fill=(170,84,20),width=2*S) for y in range(0,72,12) for x in range(-16,72,18)]
save('thatch',draw(64,64,ro))
def aw(d): [d.polygon(P(*p),fill=c) for p,c in((((0,0),(128,0),(128,64),(0,64)),(28,46,170)),(((6,26),(66,26),(66,6),(122,32),(66,58),(66,38),(6,38)),(255,250,245)),(((10,28),(70,28),(70,13),(114,32),(70,51),(70,36),(10,36)),(226,30,40)))]
save('arrow',draw(128,64,aw))
y,x=np.mgrid[0:64,0:64]; r=np.hypot(x-31.5,y-31.5)/30; n_=noise(64,64,[(4,4,.16),(8,8,.12)],13); save('puff',np.full((64,64,3),255.)*(1-.12*np.clip(y/64-.3,0,1))[...,None],np.clip((1-np.clip(r+n_,0,1)**2)*230,0,255)*(r<.98))
save('plain',np.full((16,16,3),255.)); y,x=np.mgrid[0:64,0:64]; r=np.clip(np.hypot(x-31.5,y-31.5)/30.5,0,1); save('shadow',np.full((64,64,3),255.),(1-r*r*(3-2*r))*205)
print('fertig')
