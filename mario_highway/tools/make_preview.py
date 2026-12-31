#!/usr/bin/env python3
"""Vorschaubilder und 20-s-Streckenvorschau in 1920x1080 aus der fertigen SZS (ueber ../../tools/export_scene.py).
Aufruf: make_preview.py <scene.json> <musikdatei> <ausgabeordner> <tmp> [stills|test|video]"""
import sys, os, json, subprocess, shutil
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from track import H,B
SC,MUS,OUT,TMP=sys.argv[1:5]; MODE=sys.argv[5]; FPS=24; W,HT=1920,1080; RJS=os.path.join(HERE,'..','..','tools','render.js')
def h(n,o,v,y): return (H,n,o,v,y)
def b(n,o,v,y): return (B,n,o,v,y)
def pos(k): p,n,o,v,y=k; q=p.m(p.S((n,o))); return p.P3(np.array(q),np.array(float(v)),float(y))
def spline(keys,t):
    P=np.array([pos(k) for k in keys]); n=len(P)-1; P=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); x=min(t*n,n-1e-9); i=int(x); u=x-i; a,q,c,d=P[i:i+4]
    return .5*(2*q+(c-a)*u+(2*a-5*q+4*c-d)*u*u+(3*q-a-3*c+d)*u**3)
SHOTS=[ # Dauer, Kamerapunkte, Blickpunkte, Winkel, Startbild
 (3.0,[h('start',-62,-300,1150),h('start',-47,-300,1250),h('start',-31,-250,1500)],[h('start',0,0,2300),h('start',0,0,2400),h('start',4,0,2500)],50,0),
 (2.2,[h('s2',-6,-500,900),h('s2',10,-600,850),h('f0',4,-700,900)],[h('f0',16,300,1300),h('f1',10,200,1300),h('f1',12,-600,1100)],54,40),
 (2.4,[h('h2',0,-900,900),h('h3',-4,-700,850),h('h4',-10,-700,900)],[h('h4',0,600,500),h('h5',-6,200,500),h('h6',-6,0,500)],56,0),
 (2.4,[b('b1',0,0,1500),b('b2',4,0,1150),b('b4',-8,0,950)],[b('b4',0,0,200),b('b5',4,0,300),b('b6',6,300,400)],56,60),
 (2.0,[b('b8',6,0,900),b('w0',-8,0,850),b('w0',12,0,800)],[b('w0',8,0,900),b('w0',28,0,700),b('w1',10,0,400)],54,20),
 (2.3,[b('d0',4,-900,800),b('d1',0,-900,750),b('d2',-8,-700,800)],[b('d2',0,500,700),b('d3',0,300,900),b('g',0,0,1400)],56,0),
 (1.9,[b('g3',0,0,800),b('u0',0,0,750),b('x',10,0,800)],[b('x',6,0,1100),b('u1',6,0,900),b('u3',0,500,900)],58,90),
 (1.7,[h('m1',2,0,850),h('t1',-2,300,800),h('t2',4,300,800)],[h('t1',4,300,900),h('t2',12,0,800),h('t4',0,0,800)],60,0),
 (2.1,[h('t5',-6,-300,900),h('t5',10,-250,950),h('t5',24,-250,1050)],[h('start',0,0,1900),h('start',0,0,2150),h('start',0,0,2350)],50,30)]
STILLS=[('01_startbogen',h('start',-46,-300,1200),h('start',0,-100,2350),52,37),('02_gabelung',h('f0',-9,-500,900),h('f1',12,100,1250),52,60),
 ('03_mario_highway',h('h2',8,-900,850),h('h4',4,300,600),56,25),('04_abfahrt_zum_strand',b('b2',0,0,1300),b('b5',0,0,200),56,90),
 ('05_dschungelbruecke',b('w0',-13,0,850),b('w0',24,0,900),52,10),('06_mario_beach',b('d1',7,-900,850),b('d3',0,400,1000),56,70),
 ('07_unter_dem_highway',b('g3',-4,300,900),b('u1',0,-300,1500),60,20),('08_mario_tunnel',h('m1',-13,200,900),h('t0',6,500,1500),56,130)]
def render(shots,d,w,hh,aa,parts=os.cpu_count()):
    shutil.rmtree(d,ignore_errors=True); json.dump(shots,open(f'{TMP}/shots.json','w')); ps=[subprocess.Popen(['node',RJS,SC,f'{TMP}/shots.json',d,str(w),str(hh),str(aa),f'{i}/{parts}']) for i in range(parts)]
    assert all(p.wait()==0 for p in ps) and len(os.listdir(d))==len(shots)
os.makedirs(OUT,exist_ok=True); from PIL import Image
if MODE=='stills':
    render([dict(p=pos(c).tolist(),q=pos(q).tolist(),fov=fv,f=f,name=n+'.png') for n,c,q,fv,f in STILLS],f'{TMP}/st',W,HT,2); sh=Image.new('RGB',(2*960+30,4*540+50),(12,16,34))
    for i,(n,*_) in enumerate(STILLS): im=Image.open(f'{TMP}/st/{n}.png').convert('RGB').resize((W,HT),Image.LANCZOS); im.save(f'{OUT}/{n}.png',optimize=True); sh.paste(im.resize((960,540),Image.LANCZOS),(10+i%2*970,10+i//2*550))
    sh.save(f'{OUT}/uebersicht.jpg',quality=93); sys.exit()
fr=[]; t0=0
for d,c,q,fv,f0 in SHOTS:
    n=round((t0+d)*FPS)-round(t0*FPS); t0+=d
    for i in range(n): t=i/max(1,n-1); fr.append(dict(p=spline(c,t).tolist(),q=spline(q,t).tolist(),fov=fv,f=f0+i*60/FPS,name=f'{len(fr):05d}.jpg'))
assert len(fr)==20*FPS,len(fr)
if MODE=='test':
    fr=fr[::20]; render(fr,f'{TMP}/te',640,360,1); X=Image.new('RGB',(5*484,5*274)); [X.paste(Image.open(f'{TMP}/te/{x["name"]}').resize((480,270)),(i%5*484,i//5*274)) for i,x in enumerate(fr)]; X.save(f'{TMP}/te.jpg'); sys.exit()
render(fr,f'{TMP}/fr',W,HT,1)
subprocess.run(['ffmpeg','-v','error','-y','-framerate',str(FPS),'-i',f'{TMP}/fr/%05d.jpg','-i',MUS,'-map','0:v','-map','1:a','-vf','format=yuv420p','-c:v','libx264','-preset','medium','-crf','18','-af','afade=t=out:st=18.4:d=1.6','-c:a','aac','-b:a','192k','-ac','2','-t','20','-movflags','+faststart',f'{OUT}/streckenvorschau.mp4'],check=True,stdin=subprocess.DEVNULL)
