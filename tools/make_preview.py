#!/usr/bin/env python3
"""Vorschaubilder und animierte Streckenvorschau aus der fertigen SZS.
Aufruf: make_preview.py <scene.json> <mp3> <ausgabeordner> <tmp> [stills|video|test]"""
import sys, os, json, subprocess, shutil
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from track import P3,S,SCALE,height
SC,MP3,OUT,TMP=sys.argv[1:5]; MODE=sys.argv[5] if len(sys.argv)>5 else 'video'; HERE=os.path.dirname(os.path.abspath(__file__)); FPS=24; W,H=1024,576
def pos(k): s,v,h=k; q=S(s); return P3(np.array(q),np.array(v*SCALE),height(q)+h)
def spline(keys,t):
    """Catmull-Rom ueber die Stuetzpunkte, t 0..1"""
    P=np.array([pos(k) for k in keys]); n=len(P)-1; 
    if n==0: return P[0]
    P=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); x=min(t*n,n-1e-9); i=int(x); u=x-i; a,b,c,d=P[i:i+4]
    return .5*(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u*u+(3*b-a-3*c+d)*u**3)
def a(n,o,v,h): return ((n,o),v,h)
# Dauer (s), Kamerapunkte, Blickpunkte, Oeffnungswinkel, Startbild der Animation
SHOTS=[
 (3.0,[a('start',-14,0,560),a('start',-8,0,620),a('start',-2,0,760)],[a('start',2,0,1350),a('mouth',4,0,1300),a('t1',0,-3,1300)],52,0),
 (2.6,[a('t1',-2,-2,700),a('t2',2,-1,800),a('t3',2,-1,650)],[a('t2',4,-13,1900),a('gate',-3,-3,1500),a('gate',3,0,1000)],54,60),
 (2.8,[a('room',-2,-3,900),a('fork0',-7,-4,850),a('fork0',1,-7,800)],[a('room2',4,8,300),a('fork0',9,7,400),a('fork2',0,6,500)],56,20),
 (2.8,[a('r1',12,4,650),a('r2',0,2,650),a('r2',6,1,1000)],[a('r2',5,0,400),a('r2',12,0,500),a('r3',8,0,300)],54,0),
 (2.6,[a('cany2',-3,2,700),a('cany2',3,3,650),a('cany2',8,4,600)],[a('dino',4,-6,1500),a('dino',5,-7,1650),a('dino',6,-8,1900)],54,40),
 (3.4,[a('f0',-3,1,1500),a('f1',2,0,1350),a('f2',2,1,1100)],[a('f1',4,4,300),a('f2',8,2,300),a('f5',0,0,700)],56,0),
 (2.8,[a('start',-26,0,650),a('start',-20,0,620),a('start',-15,0,600)],[a('start',0,0,1300),a('start',0,0,1350),a('start',0,0,1400)],46,30)]
STILLS=[ # Name, Kamera, Blick, Winkel, Animationsbild
 ('01_start',a('start',-13,0,600),a('start',2,0,1350),52,37),('02_felssaeule_und_tor',a('t1',-1,-3,800),a('t2',8,-9,1700),56,60),
 ('03_lavahoehle',a('room',0,-4,900),a('fork0',8,8,350),58,25),('04_lavafluss_ringe',a('r5',-5,-9,850),a('r6',4,0,350),54,90),
 ('05_sprungrampe',a('r1',14,4,700),a('r2',12,0,450),54,10),('06_dinosaurier',a('cany2',3,3,650),a('dino',5,-7,1750),54,70),
 ('07_lavafeld',a('f0',-4,0,1700),a('f2',4,1,250),58,20),('08_tempelbogen',a('f3',9,7,800),a('arch',0,0,1100),54,130)]
def render(shots,d,w,h,aa,parts=os.cpu_count()):
    shutil.rmtree(d,ignore_errors=True); json.dump(shots,open(f'{TMP}/shots.json','w'))
    ps=[subprocess.Popen(['node',f'{HERE}/render.js',SC,f'{TMP}/shots.json',d,str(w),str(h),str(aa),f'{i}/{parts}']) for i in range(parts)]
    assert all(p.wait()==0 for p in ps); assert len(os.listdir(d))==len(shots)
os.makedirs(OUT,exist_ok=True)
if MODE=='stills':
    from PIL import Image
    render([dict(p=pos(c).tolist(),q=pos(q).tolist(),fov=fv,f=f,name=n+'.png') for n,c,q,fv,f in STILLS],f'{TMP}/st',1280,720,2)
    sh=Image.new('RGB',(2*960+30,4*540+50),(20,10,8))
    for i,(n,*_) in enumerate(STILLS):
        im=Image.open(f'{TMP}/st/{n}.png').convert('RGB'); im=im.resize((1280,720),Image.LANCZOS) if im.size!=(1280,720) else im; im.save(f'{OUT}/{n}.png'); sh.paste(im.resize((960,540),Image.LANCZOS),(10+i%2*970,10+i//2*550))
    sh.save(f'{OUT}/uebersicht.jpg',quality=93); sys.exit()
fr=[]; t0=0
for d,c,q,fv,f0 in SHOTS:
    n=round((t0+d)*FPS)-round(t0*FPS)
    for i in range(n): t=i/max(1,n-1); fr.append(dict(p=spline(c,t).tolist(),q=spline(q,t).tolist(),fov=fv,f=f0+i*60/FPS,name=f'{len(fr):05d}.jpg'))
    t0+=d
assert len(fr)==20*FPS,len(fr)
if MODE=='test': fr=fr[::20]
render(fr,f'{TMP}/fr',W//(2 if MODE=='test' else 1),H//(2 if MODE=='test' else 1),1 if MODE=='test' else 2)
if MODE=='test': sys.exit()
# Musik ab dem Einsatz des Hauptthemas (40,3 s), zum Schluss ausgeblendet
subprocess.run(['ffmpeg','-v','error','-y','-framerate',str(FPS),'-i',f'{TMP}/fr/%05d.jpg','-ss','36.56','-i',MP3,'-map','0:v','-map','1:a','-vf',f'scale={W}:{H}:flags=lanczos,format=yuv420p','-c:v','libx264','-preset','slow','-crf','15','-af','afade=t=in:d=0.05,afade=t=out:st=18.6:d=1.4','-c:a','aac','-b:a','192k','-ar','32000','-ac','2','-t','20','-movflags','+faststart',f'{OUT}/streckenvorschau.mp4'],check=True)
