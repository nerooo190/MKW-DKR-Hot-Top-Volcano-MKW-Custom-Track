#!/usr/bin/env python3
"""Erzeugt alle Texturen: Originaltexturen werden aus dem N64-Video gewonnen
(entzerrt, Vertex-Schattierung entfernt, kachelbar gemacht), der Rest gezeichnet.
Aufruf: make_textures.py <video.mp4> <ausgabeordner>"""
import sys, subprocess, io, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter
VIDEO, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(7)

def frame(t):
    b = subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',VIDEO,'-frames:v','1','-f','image2pipe','-c:v','png','-'],capture_output=True).stdout
    return Image.open(io.BytesIO(b)).convert('RGB')

def flatten(a, sig, mean=None, contrast=1.0):
    low = np.stack([gaussian_filter(a[...,c], sig, mode='reflect') for c in range(3)],-1)
    m = a.reshape(-1,3).mean(0) if mean is None else np.array(mean,float)
    r = a/np.maximum(low,4)
    return np.clip(m*(1+(r-1)*contrast),0,255)

def tile(a, f=0.3):
    """nahtlos kachelbar: ueberlappendes Ende je Achse auf den Anfang ueberblenden"""
    N=a.shape[0]
    for ax in (0,1):
        a=np.moveaxis(a,ax,0); n=a.shape[0]; o=int(n*f); m=n-o
        k=np.linspace(0,1,o); k=(k*k*(3-2*k))[:,None,None]
        c=a[:m].copy(); c[:o]=a[m:]*(1-k)+a[:o]*k
        a=np.moveaxis(c,0,ax)
    return np.asarray([np.asarray(Image.fromarray(a[...,i].astype('float32')).resize((N,N),Image.BICUBIC)) for i in range(a.shape[2])]).transpose(1,2,0)

def crop(t, box, size=(256,256)):
    return np.asarray(frame(t).crop(box).resize(size,Image.LANCZOS)).astype(float)

def save(n,a):
    im = a if isinstance(a,Image.Image) else Image.fromarray(np.clip(a,0,255).astype('uint8'))
    im.save(f'{OUT}/{n}.png'); print(n,im.size,im.mode)

def noise(h,w,scales,seed=0):
    r=np.random.default_rng(seed); o=np.zeros((h,w))
    for sy,sx,amp in scales:
        o+=amp*(lambda n:(n-n.mean())/n.std())(gaussian_filter(r.standard_normal((h,w)),(sy,sx),mode='wrap'))
    return o

# --- Felstexturen aus dem Video ------------------------------------------------
save('cave',  tile(flatten(crop(20.8,(1010,300,1330,620)),45,(214,92,26),1.25)))
save('ledge', tile(flatten(crop(25.3,(560,800,860,1070)),45,(236,156,44),1.15)))
g = flatten(crop(8.8,(20,960,330,1072)),50,(206,116,34),1.5)
g += noise(256,256,[(6,18,5),(14,40,9),(2,5,3)],3)[...,None]*np.array([1,.62,.25])
save('ground',tile(g))
save('canyon',tile(flatten(crop(14.9,(1010,735,1330,1060)),50,(222,168,44),1.5)))
b = crop(17.1,(201,508,533,772))
save('block', flatten(b,70,(238,214,40),1.3)*0.55 + np.clip(b*2.05,0,255)*0.45)
lv = crop(34.4,(880,800,1330,1070))
save('lava',  tile(flatten(lv,70,(255,226,40),1.15)))

# --- Himmel: eine Periode des N64-Panoramas (zwischen den beiden Ausbruechen) ----
sk = frame(9.0).crop((61,0,890,520)).resize((512,256),Image.LANCZOS)
s = np.asarray(sk).astype(float)
n=64  # Naht horizontal ueberblenden
e = np.asarray(frame(9.0).crop((61,0,890+104,520)).resize((512+64,256),Image.LANCZOS)).astype(float)
k = np.linspace(0,1,n)[None,:,None]
s = e[:,:512].copy(); s[:,:n] = e[:,512:512+n]*(1-k)+e[:,:n]*k
s[:20] *= np.linspace(0.0,1,20)[:,None,None]     # nach oben ins Schwarze
s[-46:] = s[-46:]*np.linspace(1,0,46)[:,None,None]+np.array([26,6,2])*np.linspace(0,1,46)[:,None,None]
save('sky', s)

# --- Krustenkante (Uferwand zur Lava): oben Fels, unten verkohlt + Lava ----------
H,W=128,256
led = np.asarray(Image.open(f'{OUT}/ground.png').resize((256,256))).astype(float)[:H]*np.array([.62,.52,.42])
edge = 74+noise(1,W,[(0.001,9,7),(0.001,3,5)],5)[0]
edge2= edge+16+noise(1,W,[(0.001,5,5),(0.001,2,4)],6)[0]
yy=np.arange(H)[:,None]
a=led*(1-0.45*np.clip(yy/70,0,1))[...,None]
char=np.clip((yy-edge[None])/5,0,1)[...,None]
a=a*(1-char)+np.array([18,6,2])*char
rim=np.clip(1-np.abs(yy-edge2[None])/6,0,1)[...,None]
hot=np.clip((yy-edge2[None])/3,0,1)[...,None]
a=a*(1-hot)+np.array([255,216,40])*hot
a=a*(1-.8*rim)+np.array([225,60,8])*.8*rim
save('crust',a)

# --- Lavafall / Lava-Tropfstein (senkrechte Straehnen) ---------------------------
st = noise(256,256,[(60,2.2,1.0),(40,6,1.2),(22,1.2,.35)],9); st=(st-st.min())/(st.max()-st.min())
c0,c1,c2=np.array([206,84,6]),np.array([250,160,22]),np.array([255,238,110])
t=st[...,None]
save('lavafall',np.where(t<.5,c0+(c1-c0)*t*2,c1+(c2-c1)*(t*2-1)))

S=4
# --- Startbanner mit Streckennamen (Stil des Beispiels: rot, Karorand, cremefarbene Schrift) ---
W_,H_=1800,300; im=Image.new('RGB',(W_,H_),(176,22,16)); dr=ImageDraw.Draw(im); q=25
for y in range(H_//q):
    for x in range(W_//q):
        if y<2 or y>=H_//q-2: dr.rectangle([x*q,y*q,x*q+q-1,y*q+q-1],fill=(250,205,40) if (x+y)%2 else (150,14,12))
from PIL import ImageFont
ft=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',150); tx='DKR HOT TOP VOLCANO'; b=ft.getbbox(tx,stroke_width=9)
t=Image.new('RGBA',(b[2]-b[0],b[3]-b[1])); ImageDraw.Draw(t).text((-b[0],-b[1]),tx,font=ft,fill=(255,250,225),stroke_width=9,stroke_fill=(70,6,6)); t=t.resize((1700,150),Image.LANCZOS); im.paste(t,(50,75),t)
save('banner',im.resize((1024,128),Image.LANCZOS))

# --- Rotes Pfeilschild (zeigt nach links), Freistellung ueber Alpha ----------------
im=Image.new('RGBA',(256*S,128*S),(150,14,20,0)); d=ImageDraw.Draw(im)
P=[(6,64),(104,8),(92,44),(250,30),(226,64),(250,98),(92,84),(104,120)]
d.polygon([(x*S,y*S) for x,y in P],fill=(120,8,16,255)); 
c=np.mean(P,0); Q=[(6+(x-6)*.95+4,64+(y-64)*.86) for x,y in P]
d.polygon([(x*S,y*S) for x,y in Q],fill=(232,40,52,255))
d.polygon([(20*S,62*S),(94*S,20*S),(84*S,52*S),(222*S,42*S),(214*S,54*S),(80*S,62*S)],fill=(255,120,120,255))
a=np.asarray(im.resize((256,128),Image.LANCZOS)).copy(); a[...,3]=np.where(a[...,3]>127,255,0)
a[a[...,3]==0,:3]=(150,14,20); save('sign',Image.fromarray(a,'RGBA'))

# --- DKR-Zipper: Sternring (Freistellung) und Bodenfeld -------------------------------
def burst(d,cx,cy,r1,r2,n,col,rot=0):
    d.polygon([(cx+(r1 if i%2==0 else r2)*math.cos(math.pi*i/n+rot),cy+(r1 if i%2==0 else r2)*math.sin(math.pi*i/n+rot)) for i in range(2*n)],fill=col)
im=Image.new('RGBA',(256*S,256*S),(250,190,20,0)); d=ImageDraw.Draw(im); c=128*S
for k,(r1,r2,col) in enumerate(((126,108,(252,200,24,255)),(118,100,(222,30,12,255)),(106,88,(252,200,24,255)),(97,80,(222,30,12,255)),(86,70,(252,214,60,255)),(80,64,(250,190,20,0)))): burst(d,c,c,r1*S,r2*S,10,col)
a=np.asarray(im.resize((256,256),Image.LANCZOS)).copy(); a[...,3]=np.where(a[...,3]>127,255,0); save('ring',Image.fromarray(a,'RGBA'))
im=Image.new('RGB',(256*S,256*S),(206,26,10)); d=ImageDraw.Draw(im)
for i in range(0,256,16): d.line([(0,i*S),(256*S,i*S)],fill=(236,60,14),width=2*S)
for j in range(2):
    y=j*128
    d.polygon([(p*S,(q+y)*S) for p,q in((128,8),(232,72),(232,112),(128,50),(24,112),(24,72))],fill=(255,226,60))
    d.polygon([(p*S,(q+y)*S) for p,q in((128,18),(224,78),(224,96),(128,38),(32,96),(32,78))],fill=(255,250,190))
d.rectangle([0,0,11*S,256*S],fill=(252,180,16)); d.rectangle([245*S,0,256*S,256*S],fill=(252,180,16))
save('zipper',im.resize((256,256),Image.LANCZOS))
im2=Image.new('RGB',(256*S,256*S),(18,60,150)); d=ImageDraw.Draw(im2)
for i in range(0,256,16): d.line([(0,i*S),(256*S,i*S)],fill=(30,110,205),width=2*S)
for j in range(2):
    y=j*128; d.polygon([(p*S,(q+y)*S) for p,q in((128,8),(232,72),(232,112),(128,50),(24,112),(24,72))],fill=(255,246,200))
d.rectangle([0,0,11*S,256*S],fill=(20,190,240)); d.rectangle([245*S,0,256*S,256*S],fill=(20,190,240))
save('jump',im2.resize((256,256),Image.LANCZOS))

# --- Lavafontaene (weicher Alpha-Verlauf) -----------------------------------------------
h,w=128,64; yy,xx=np.mgrid[0:h,0:w]; u=(xx-31.5)/32; v=yy/h
wid=.22+.66*v**1.1+.10*np.sin(v*17)*v; r=np.abs(u+.10*np.sin(v*9))/wid
al=np.clip(1.25*(1-r**2),0,1)*np.clip(v*5,0,1)*np.clip((1-v)*6,0,1)
core=np.clip(1-r*1.4,0,1)
rgb=np.stack([np.full_like(al,255),np.clip(150+110*core,0,255),20+150*core],-1)
save('plume',Image.fromarray(np.dstack([rgb,al*235]).astype('uint8'),'RGBA'))
save('plain',np.full((16,16,3),255.0))
# --- Schatten: weicher runder Verlauf (Deckkraft), Leuchtkante der Sprungrampe ------
y,x=np.mgrid[0:64,0:64]; r=np.clip(np.hypot(x-31.5,y-31.5)/30.5,0,1); k=1-r*r*(3-2*r)
save('shadow',Image.fromarray(np.dstack([np.full((64,64,3),255.),k*205]).astype('uint8'),'RGBA'))
y,x=np.mgrid[0:256,0:256]; k=((x+y)%256<128)[...,None]; a=np.where(k,(255,232,60),(18,44,150)).astype('uint8')
save('edge',Image.fromarray(a).resize((64,64),Image.LANCZOS))
