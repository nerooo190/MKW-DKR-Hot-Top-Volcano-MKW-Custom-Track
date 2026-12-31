#!/usr/bin/env python3
"""Baut die komplette SZS. Aufruf: build.py <entpackte Referenz-SZS> <arbeitsordner> <wiimms-bin-ordner>
Aus der Referenz stammen nur itembox.brres, posteffect/ und die Material-/Shader-Vorlagen."""
import sys, os, struct, subprocess, shutil
import numpy as np
from PIL import Image
from nw4r import *
import objects as O
from objects import *
REF,WORK,BIN=map(os.path.abspath,sys.argv[1:4]); TEX=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','textures')
ARC=f'{WORK}/arc'; shutil.rmtree(ARC,ignore_errors=True); os.makedirs(ARC)
rd=lambda p:open(p,'rb').read()
P_=struct.pack

# ================================================================ course_model.brres
def dedupe(parts,uv=True):
    p=np.concatenate([a[0] for a in parts]).reshape(-1,3); u=np.concatenate([a[1] for a in parts]).reshape(-1,2); c=np.concatenate([a[2] for a in parts]).reshape(-1,3)
    p=np.round(p,1).astype('f4'); u=np.round(u,4).astype('f4'); c=np.round(np.clip(c,0,1)*255/3).astype(int)*3; c=np.c_[c,np.full(len(c),255)]
    P,ip=np.unique(p,axis=0,return_inverse=True); U,iu=np.unique(u,axis=0,return_inverse=True); C,ic=np.unique(c,axis=0,return_inverse=True)
    assert max(len(P),len(U),len(C))<65535
    return P,U,C,np.stack([ip.ravel(),ic.ravel(),iu.ravel()],-1).reshape(-1,3,3)
MATS=[dict(name='ground',tex='ground'),dict(name='ledge',tex='ledge'),dict(name='cave',tex='cave'),dict(name='canyon',tex='canyon'),dict(name='block',tex='block'),
 dict(name='lava',tex='lava'),dict(name='crust',tex='crust',wrap=(1,0)),dict(name='lavafall',tex='lavafall'),dict(name='banner',tex='banner',wrap=(0,0)),
 dict(name='plain',tex='plain',minf=1),dict(name='zipper',tex='zipper'),dict(name='jump',tex='jump'),dict(name='ring',tex='ring',alpha='cut',wrap=(0,0)),dict(name='sign',tex='sign',alpha='cut',wrap=(0,0)),
 dict(name='edge',tex='edge'),dict(name='shadow',tex='shadow',alpha='blend',wrap=(0,0),minf=1),
 dict(name='plume',tex='plume',alpha='blend',wrap=(0,0),minf=1)]
mi={m['name']:i for i,m in enumerate(MATS)}; objs=[]
for (m,b),parts in M.m.items():
    p,u,c,t=dedupe(parts); objs.append(dict(name=m if b==0 else f'{m}_{BONES[b][0]}',mat=mi[m],bone=b,pos=p,uv=u,col=c,tri=t))
objs.sort(key=lambda o:(o['mat'],o['bone']))
tpl=Template(rd(f'{REF}/course_model.brres'),'mesa')
def tex(n,fmt='CMPR',mips=4): return (n,tex0(n,np.asarray(Image.open(f'{TEX}/{n}.png').convert('RGBA')),fmt,mips),32)
texs=[tex(m['tex'],dict(plume='RGB5A3',shadow='IA8').get(m['tex'],'CMPR'),1 if m.get('minf')==1 else 4) for m in MATS]
srt=srt0('course',480,dict(lava=(1,2),lavafall=(0,-7),zipper=(0,8),jump=(0,8),edge=(4,0)))
chr_=chr0('course',NF,ANIM)
b=build_brres([('3DModels(NW4R)',[('course',mdl0('course',BONES,MATS,objs,tpl),32)]),('Textures(NW4R)',texs),('AnmTexSrt(NW4R)',[('course',srt,32)]),('AnmChr(NW4R)',[('course',chr_,32)])])
open(f'{ARC}/course_model.brres','wb').write(b)

# ================================================================ vrcorn (Himmel, 4 Perioden wie im N64-Original)
el=np.radians(np.array([-60,-22,-6,0,8,18,30,42,54,66,90.])); vv=np.clip((54-np.degrees(el))/59,0.004,.996); az=np.radians(np.arange(0,361,15)); R=47000
Pm=np.stack([np.stack([np.cos(el)[:,None]*np.cos(az)*R,np.broadcast_to(np.sin(el)[:,None]*R,(len(el),len(az))),np.cos(el)[:,None]*np.sin(az)*R],-1)])[0]
SK=Mesh(); shade_=np.array([.25,.6,1,1,1,1,1,1,1,1,1.])[:,None,None]*np.ones((len(el),len(az),3)); SK.grid('sky',Pm,np.stack([np.broadcast_to(np.degrees(az)/90,vv.shape+az.shape),np.broadcast_to(vv[:,None],vv.shape+az.shape)],-1),shade_)
p,u,c,t=dedupe(SK.m[('sky',0)]); tv=Template(rd(f'{REF}/vrcorn_model.brres')); tv.obj=tpl.obj  # alle Attribute mit 16-Bit-Index
b=build_brres([('3DModels(NW4R)',[('vrcorn',mdl0('vrcorn',[('vrcorn',-1,(0,0,0))],[dict(name='sky',tex='sky',wrap=(1,0),minf=1)],[dict(name='sky',mat=0,bone=0,pos=p,uv=u,col=c,tri=t)],tv),32)]),('Textures(NW4R)',[tex('sky','RGB565',1)])])
open(f'{ARC}/vrcorn_model.brres','wb').write(b)

# ================================================================ Minimap
tris=[]
for s in SECS:
    q=np.linspace(s['a'],s['b'],max(2,int((s['b']-s['a'])/900)+1)); isl=[I for I in ISL if (s['a']-100<I['s']<s['b']+100) or (s['a']-100<I['s']+L<s['b']+100)]
    if isl:
        I=isl[0]; e=np.linspace(I['s']-I['a'],I['s']+I['a'],9); q=np.unique(np.r_[q[(q<e[0]-200)|(q>e[-1]+200)],e]) if I['s']>s['a']-100 else q
    wl,wr=widths(s,q); mv=np.array([isl[0]['v']]*len(q)) if isl else np.zeros(len(q)); h=island_v(q,isl[0]) if isl else np.zeros(len(q))
    for A,B in((np.minimum(wl,23*SCALE),mv+h),(mv-h,-wr)):
        a,b_=P3(q,A,0),P3(q,B,0); tris+=[np.stack([a[:-1],a[1:],b_[1:]],1),np.stack([a[:-1],b_[1:],b_[:-1]],1)]
T=np.concatenate(tris); T=T[np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)>100]; n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); T[n[:,1]<0]=T[n[:,1]<0][:,[0,2,1]]
mpP,ii=np.unique(np.round(T.reshape(-1,3),1).astype('f4'),axis=0,return_inverse=True)
lo,hi=mpP.min(0),mpP.max(0); ctr=(lo+hi)/2; half=max(hi[0]-lo[0],hi[2]-lo[2])/2*1.08
tm=Template(rd(f'{REF}/map_model.brres'))
b=build_brres([('3DModels(NW4R)',[('map',mdl0('map',[('map',-1,(0,0,0)),('posLD',0,(ctr[0]-half,0,ctr[2]+half)),('posRU',0,(ctr[0]+half,0,ctr[2]-half))],[dict(name='MAP1')],[dict(name='Ribbon',mat=0,bone=0,pos=mpP,tri=ii.reshape(-1,3,1))],tm),32)])])
open(f'{ARC}/map_model.brres','wb').write(b)

# ================================================================ KCL
# Auffangflaeche weit unter der Strecke (falls jemand hinausfaellt)
gx=np.linspace(-34000,34000,9); gz=np.linspace(-38000,38000,9); K.grid(FALL,np.stack(np.broadcast_arrays(gx[:,None],-1500.,gz[None]),-1),up=(0,1,0))
with open(f'{WORK}/course.obj','w') as fo:
    nv=1
    for fl,g in K.g.items():
        T=np.concatenate(g); fo.write(f'g part_{fl&31:02x}_F{fl:04X}\n')
        for x in T.reshape(-1,3): fo.write('v %.2f %.2f %.2f\n'%tuple(x))
        for i in range(len(T)): fo.write(f'f {nv+3*i} {nv+3*i+1} {nv+3*i+2}\n')
        nv+=3*len(T)
r=subprocess.run([f'{BIN}/wkclt','ENCODE',f'{WORK}/course.obj','-d',f'{ARC}/course.kcl','-o'],capture_output=True,text=True); print(r.stdout[-600:]); assert os.path.exists(f'{ARC}/course.kcl'),r.stderr

# ================================================================ KMP
def lane(rows): return table([(a,b*SCALE) for a,b in rows])
MAIN=[('start',0),('mouth',1.5),('t1',.6),('t2',0),('t3',0),(('gate',-7),0),(('tunout',3),-4),(('fork0',-6),-4.5),(('fork3',7),-2.5),('pool',-5),(('pool',4),-4),('up0',-1),('up1',0),('crest',0),(('river0',5),0),('door',0),('cany',0),('cany2',1),('dino',3),
      (('f0',2),0),(('f0',9),-5),('f1',-8.6),(('f1',9),-10.5),(('f2',-3),-9),(('f2',5),-1.5),(('f2',14),6.2),('f3',7.8),('f4',7.8),(('f4',9),5),(('arch',-3),0),('cave2',0)]
mainv=lane(MAIN)
SPL=[(('gate',-5),('tunout',1),[(('gate',-5),3),(('gate',4),7.6),(('tunout',-5),7.4),(('tunout',1),2)],[(('gate',-5),-3),(('gate',4),-7.6),(('tunout',-5),-7.4),(('tunout',1),-5)]),
     (('fork0',-3),('fork3',5),[(('fork0',-3),0),(('fork0',4),9),('fork1',14.7),('fork2',14.7),(('fork3',-3),11.9),(('fork3',0),9.9),(('fork3',2),6.4),(('fork3',5),2)],[(('fork0',-3),-5),(('fork0',5),-8),('fork1',-9.1),('fork2',-9.1),('fork3',-7.5),(('fork3',5),-4)]),
     (('river0',6),('door',-3),[(('river0',6),4),(('river0',14),9),('r1',10.6),('r4',10.6),('r6',10.3),('r8',9.6),(('door',-7),8.6),(('door',-3),2.5)],[(('river0',6),-4),(('river0',14),-9),('r1',-10.2),('r4',-10.4),('r6',-10.8),('r8',-10.4),(('door',-7),-8.6),(('door',-3),-2.5)])]
def path(a,b,fn,step=1900):
    n=max(2,int(round((b-a)/step))+1); q=np.linspace(a,b,n); return P3(q,fn(q),height(q)+40),q
groups=[]; cur=S('start')-600; ROUTES=[]
for a,b,l_,r_ in SPL:
    groups.append(('m',path(cur,S(a)-900,mainv))); groups.append(('l',path(S(a),S(b),lane(l_)))); groups.append(('r',path(S(a),S(b),lane(r_)))); cur=S(b)+900
groups.append(('m',path(cur,S('start')+L-2300,mainv)))
nx={}; 
for i,(k,_) in enumerate(groups): nx[i]=[i+1,i+2] if k=='m' and i+2<len(groups) else ([i+2] if k=='l' else ([i+1] if k=='r' else [0]))
pv={i:[j for j in nx if i in nx[j]] for i in nx}
f6=lambda x:bytes(x+[255]*(6-len(x)))
enpt=itpt=enph=b''; cnt=0
for i,(k,(pp,q)) in enumerate(groups):
    enph+=P_('>BB',cnt,len(pp))+f6(pv[i])+f6(nx[i])+b'\0\0'; cnt+=len(pp)
    for x in pp: enpt+=P_('>4fHBB',*x,8.0 if k!='m' else 12.0,0,0,0); itpt+=P_('>4fHH',*x,10.0,0,0)
assert cnt<255
# Checkpoints
sw=lambda q:next((s for s in SECS if s['a']<=q<=s['b'] or s['a']<=q+L<=s['b']))
nC=62; cq=np.linspace(0,L,nC,endpoint=False); ck=[]; jg=[]
RSP=[('start',0),(('t2',0),0),(('gate',8),7.6),(('room2',0),-5),(('fork2',0),-9),('up0',-1),('crest',0),('river0',0),(('r1',8),10.6),(('r2',6),4),(('r4',2),0),(('r5',8),10.4),(('r8',0),9.6),('door2',0),('cany2',1),(('f0',4),-1),('f1',-9),(('f2',6),0),(('f4',2),6.5),(('arch',6),0),('cave2',0)]
rq=np.array([S(r) for r,_ in RSP])
def vlane(v): return v*SCALE
for i,q in enumerate(cq):
    s=sw(q); w=widths(s,np.array([q])); lp,rp=LINE.pt(q,w[0][0]+900),LINE.pt(q,-w[1][0]-900); rs=int(np.where(rq<=q+1)[0][-1])
    key=0 if i==0 else (i//8 if i%8==0 and i//8<8 else -1); ck.append(P_('>4f',*lp,*rp)+P_('>4b',rs,key,i-1 if i else -1,i+1 if i<nC-1 else -1))
yaw=lambda d:float(np.degrees(np.arctan2(d[0],d[1])))
for i,(r,v) in enumerate(RSP): p=P3(np.array(S(r)),np.array(vlane(v)),height(S(r))+70); jg.append(P_('>6fHH',*p,0,yaw(LINE.tan(S(r))),0,i,0xffff))
BOX=[(('t2',-1),[-6,-3.3,0,3.3,6]),(('t2',9),[-24.5,-22]),(('gate',10),[-9.3,-6.4,6.4,9.3]),(('room2',4),[-9.5,-6.5,-3.5,-.5]),(('fork2',4),[14.7]),(('river0',4),[-9,-4.5,0,4.5,9]),(('r3',3),[-12.6,-8.6,8.6,12.6]),(('r7',6),[-12.4,-8.4,8.2,12.0]),(('cany',9),[-6,-2,2,6]),(('f1',4),[-15,-12,-9]),(('f4',5),[3.5,6.7,9.9]),(('cave1',2),[-7,-3.5,0,3.5,7])]
gobj=b''; ng=0; BOXP=[]
for r,vs in BOX:
    for v in vs:
        p=P3(np.array(S(r)),np.array(v*SCALE),height(S(r))+150); BOXP.append(p); gobj+=P_('>HH9fH8HH',101,0,*p,0,yaw(LINE.tan(S(r))),0,1,1,1,0xffff,*[0]*8,7); ng+=1
# Kamerafahrten der Streckenvorstellung
CAMS=[((('start',-6),2,1750,('t1',0),3,1500),(('t2',3),-3,700,('gate',-3),0,800)), ((('drop',0),2,2300,('r1',0),-1.5,1500),(('r3',0),0,300,('r5',0),0,500)), ((('dino',8),5,2300,('f1',9),2,2300),(('f3',4),0,700,('arch',0),0,1300))]
def cp(r,v,h): return P3(np.array(S(r)),np.array(v*SCALE),height(S(r))+h)
poti=b''; came=b''; TIME=170.0
e=cp(('start',-10),4,900); came+=P_('>4B3H2B15f',0,255,0,255,0,30,0,0,0,*e,0,0,0,85,40,-30,-1,550,-5,1,0,0)
for i,((r0,v0,h0,r1,v1,h1),(a0,w0,g0,a1,w1,g1)) in enumerate(CAMS):
    p0,p1,q0,q1=cp(r0,v0,h0),cp(r1,v1,h1),cp(a0,w0,g0),cp(a1,w1,g1); sp=int(round(np.linalg.norm(p1-p0)/TIME)); poti+=P_('>HBB',2,0,0)+P_('>3fHH',*p0,sp,0)+P_('>3fHH',*p1,sp,0)
    came+=P_('>4B3H2B15f',5,i+2 if i<2 else 255,0,i,0,0,int(np.linalg.norm(q1-q0)/TIME*100)&0xffff,0,0,*p0,0,0,0,45,45,*q0,*q1,TIME)
st=P3(np.array(S('start')-520.),np.array(0.),height(0)+10); ktpt=P_('>6fhH',*st,0,yaw(LINE.tan(0)),0,-1,0)
SEC=[('KTPT',1,0,ktpt),('ENPT',cnt,0,enpt),('ENPH',len(groups),0,enph),('ITPT',cnt,0,itpt),('ITPH',len(groups),0,enph),('CKPT',nC,0,b''.join(ck)),('CKPH',1,0,P_('>BB',0,nC)+f6([0])+f6([0])+b'\0\0'),('GOBJ',ng,0,gobj),('POTI',3,6,poti),('AREA',0,0,b''),('CAME',4,0x0101,came),('JGPT',len(RSP),0,b''.join(jg)),('CNPT',0,0,b''),('MSPT',0,0,b''),('STGI',1,0,bytes.fromhex('0301000100ffffff4b000000'))]
body=b''; off=[]
for t,n,x,d in SEC: off.append(len(body)); body+=t.encode()+P_('>HH',n,x)+d
kmp=b'RKMD'+P_('>IHHI',16+60+len(body),15,76,0x9d8)+P_('>15I',*off)+body; open(f'{ARC}/course.kmp','wb').write(kmp)

# ================================================================ Packen
shutil.copy(f'{REF}/itembox.brres',ARC); shutil.copytree(f'{REF}/posteffect',f'{ARC}/posteffect')
import json
def arr(x): return [float(v) for v in x]
json.dump(dict(boxes=[arr(p) for p in BOXP],L=float(L)),open(f'{WORK}/meta.json','w'))
r=subprocess.run([f'{BIN}/wszst','CREATE',ARC,'-d',f'{WORK}/senior_course.szs','-o','--szs'],capture_output=True,text=True); print(r.stdout[-500:],r.stderr[-300:])
print('SZS',os.path.getsize(f'{WORK}/senior_course.szs'),'Punkte',cnt,'Gruppen',len(groups),'Boxen',ng)
