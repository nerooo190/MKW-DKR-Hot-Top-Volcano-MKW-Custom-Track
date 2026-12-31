#!/usr/bin/env python3
"""Baut die SZS von Mario Highway / Mario Beach. Aufruf: build.py <entpackte Referenz-SZS> <arbeitsordner> <wiimms-bin-ordner> [beach]
'beach' sperrt den Highway (Runden fuehren nur ueber den Beach). Aus der Referenz stammen itembox.brres, posteffect/ und Kopf-Vorlagen."""
import sys, os, struct, subprocess, shutil, json
import numpy as np
from PIL import Image
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HERE,'..','..','tools')); sys.path.insert(0,HERE)
import importlib.util
sp=importlib.util.spec_from_file_location('nw4r',os.path.join(HERE,'..','..','tools','nw4r.py')); nw=importlib.util.module_from_spec(sp); sp.loader.exec_module(nw)
Template,tex0,srt0,chr0,build_brres,mdl0=nw.Template,nw.tex0,nw.srt0,nw.chr0,nw.build_brres,nw.mdl0
import scenery as O
from scenery import *
REF,WORK,BIN=map(os.path.abspath,sys.argv[1:4]); BEACH='beach' in sys.argv[4:]; TEX=os.path.join(HERE,'..','textures')
ARC=f'{WORK}/arc'; shutil.rmtree(ARC,ignore_errors=True); os.makedirs(ARC); rd=lambda p:open(p,'rb').read(); P_=struct.pack
if BEACH:   # Absperrung quer ueber die Highway-Einfahrt und die Highway-Ausfahrt
    for A,D,sg in((Uf[5],Uf[1][-1],1),(Um[0][0],Um[5],-1)):
        n=9; X=np.stack([A*(1-k)+D*k for k in np.linspace(0,1,n)]); d=D-A; ln=np.linalg.norm(d); u=np.linspace(0,round(ln/1500),n); M.grid('bblue',np.stack([X+UP*420,X-UP*20],1),np.stack([np.stack([u,0*u],-1),np.stack([u,0*u+1],-1)],1),1.); o=np.cross(d/ln,UP)
        for z in(1,-1): K.grid(WALL,np.stack([X-UP*150,X+UP*2600],1),up=o*z)
        M.grid('plain',np.stack([X+UP*420,X+UP*420+o*200],1),0.,(.36,.46,.96)); M.grid('bblue',np.stack([X+UP*420+o*200,X-UP*20+o*200],1),np.stack([np.stack([u,0*u],-1),np.stack([u,0*u+1],-1)],1),1.)
# ================================================================ course_model.brres
def dedupe(parts):
    p=np.concatenate([a[0] for a in parts]).reshape(-1,3); u=np.concatenate([a[1] for a in parts]).reshape(-1,2); c=np.concatenate([a[2] for a in parts]).reshape(-1,3)
    p=np.round(p,1).astype('f4'); u=np.round(u,4).astype('f4'); c=np.round(np.clip(c,0,1)*255/3).astype(int)*3; c=np.c_[c,np.full(len(c),255)]
    P,ip=np.unique(p,axis=0,return_inverse=True); U,iu=np.unique(u,axis=0,return_inverse=True); C,ic=np.unique(c,axis=0,return_inverse=True); assert max(len(P),len(U),len(C))<65535
    return P,U,C,np.stack([ip.ravel(),ic.ravel(),iu.ravel()],-1).reshape(-1,3,3)
CLAMP={'arch':(0,0),'tunnel':(0,0),'hill':(0,0),'palm':(0,0),'board':(0,0),'arrow':(0,0),'drum':(0,0),'totem':(0,0),'cliff':(1,0),'vines':(1,0),'jungle':(1,0),'barrier':(1,0),'bred':(1,0),'bblue':(1,0),'tarrow':(1,0),'zipper':(0,0),'shadow':(0,0),'puff':(0,0)}
CUT={'hill','palm','vines','jungle'}; BL={'shadow','puff'}; NOMIP={'plain','shadow','puff'}
names=sorted({m for m,_ in M.m},key=lambda n:(n in BL,n in CUT,n)); MATS=[dict(name=n,tex=n,wrap=CLAMP.get(n,(0,0) if n.startswith('s_') else (1,1)),**(dict(alpha='cut') if n in CUT else dict(alpha='blend') if n in BL else {}),**(dict(minf=1) if n in NOMIP else {})) for n in names]
mi={n:i for i,n in enumerate(names)}; objs=[]
for (m,b),parts in M.m.items(): p,u,c,t=dedupe(parts); objs.append(dict(name=m if b==0 else f'{m}_{BONES[b][0]}',mat=mi[m],bone=b,pos=p,uv=u,col=c,tri=t))
objs.sort(key=lambda o:(o['mat'],o['bone'])); tpl=Template(rd(f'{REF}/course_model.brres'),'mesa')
def tex(n,fmt='CMPR',mips=5): return (n,tex0(n,np.asarray(Image.open(f'{TEX}/{n}.png').convert('RGBA')),fmt,mips),32)
texs=[tex(n,{'shadow':'IA8','puff':'IA8'}.get(n,'CMPR'),1 if n in NOMIP else 5) for n in names]
srt=srt0('course',NF,dict(water=(1,1),zipper=(0,8)))
b=build_brres([('3DModels(NW4R)',[('course',mdl0('course',BONES,MATS,objs,tpl),32)]),('Textures(NW4R)',texs),('AnmTexSrt(NW4R)',[('course',srt,32)]),('AnmChr(NW4R)',[('course',chr0('course',NF,ANIM),32)])]); open(f'{ARC}/course_model.brres','wb').write(b)

# ================================================================ vrcorn: Himmel und Meer unter dem Horizont
el=np.array([-1.2,2,7,13,20,28,36,46,60,90.]); vv=np.clip(1-(el+1.2)/42,0.004,.996); az=np.radians(np.arange(0,361,12)); R=47000; e_=np.radians(el); ball_=lambda e:np.stack([np.cos(e)[:,None]*np.cos(az)*R,np.broadcast_to(np.sin(e)[:,None]*R,(len(e),len(az))),np.cos(e)[:,None]*np.sin(az)*R],-1)
SK_=Mesh(); G=ball_(e_); SK_.grid('sky',G,np.stack([np.broadcast_to(np.degrees(az)/120,G.shape[:2]),np.broadcast_to(vv[:,None],G.shape[:2])],-1),1.); G=ball_(np.radians(np.array([-88,-40,-10,-1.2]))); SK_.grid('sky',G,np.array([.1,.994]),1.)
p,u,c,t=dedupe(SK_.m[('sky',0)]); tv=Template(rd(f'{REF}/vrcorn_model.brres')); tv.obj=tpl.obj
b=build_brres([('3DModels(NW4R)',[('vrcorn',mdl0('vrcorn',[('vrcorn',-1,(0,0,0))],[dict(name='sky',tex='sky',wrap=(1,0),minf=1)],[dict(name='sky',mat=0,bone=0,pos=p,uv=u,col=c,tri=t)],tv),32)]),('Textures(NW4R)',[tex('sky','RGB565',1)])]); open(f'{ARC}/vrcorn_model.brres','wb').write(b)

# ================================================================ Minimap
T=[]
for s in SECT:
    if BEACH and s['name']=='H2': continue
    k=np.unique(np.r_[np.arange(0,len(s['A']),2),len(s['A'])-1]); A,D=s['A'][k],s['D'][k]; T+=[np.stack([A[:-1],A[1:],D[1:]],1),np.stack([A[:-1],D[1:],D[:-1]],1)]
T=np.concatenate(T); n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); T[n[:,1]<0]=T[n[:,1]<0][:,[0,2,1]]; mpP,ii=np.unique(np.round(T.reshape(-1,3),1).astype('f4'),axis=0,return_inverse=True)
lo,hi=mpP.min(0),mpP.max(0); ctr=(lo+hi)/2; half=max(hi[0]-lo[0],hi[2]-lo[2])/2*1.08; tm=Template(rd(f'{REF}/map_model.brres'))
b=build_brres([('3DModels(NW4R)',[('map',mdl0('map',[('map',-1,(0,0,0)),('posLD',0,(ctr[0]-half,0,ctr[2]+half)),('posRU',0,(ctr[0]+half,0,ctr[2]-half))],[dict(name='MAP1')],[dict(name='Ribbon',mat=0,bone=0,pos=mpP,tri=ii.reshape(-1,3,1))],tm),32)])]); open(f'{ARC}/map_model.brres','wb').write(b)

# ================================================================ KCL
with open(f'{WORK}/course.obj','w') as fo:
    nv=1
    for fl,g in K.g.items():
        T=np.concatenate(g); fo.write(f'g part_{fl&31:02x}_F{fl:04X}\n'); [fo.write('v %.2f %.2f %.2f\n'%tuple(x)) for x in T.reshape(-1,3)]; [fo.write(f'f {nv+3*i} {nv+3*i+1} {nv+3*i+2}\n') for i in range(len(T))]; nv+=3*len(T)
r=subprocess.run([f'{BIN}/wkclt','ENCODE',f'{WORK}/course.obj','-d',f'{ARC}/course.kcl','-o'],capture_output=True,text=True); assert os.path.exists(f'{ARC}/course.kcl'),r.stderr+r.stdout

# ================================================================ KMP: vier Gruppen 0 = Start..Gabelung, 1 = Highway, 2 = Beach, 3 = Einmuendung..Start
f6=lambda x:bytes(x+[255]*(6-len(x)))
def groups(nx):
    pv={i:[j for j in nx if i in nx[j]] for i in nx}; return pv,nx
NX={0:[1],1:[2],2:[0]} if BEACH else {0:[1,2],1:[3],2:[3],3:[0]}
def hd(cnt): 
    pv,nx=groups(NX); o=b''; s=0
    for i,c in enumerate(cnt): o+=P_('>BB',s,c)+f6(pv[i])+f6(nx[i])+b'\0\0'; s+=c
    assert s<255; return o
mid=lambda p,q:(lambda w:((w[:,0]-w[:,2])-(w[:,1]-w[:,3]))/2)((wH if p is H else wB)(np.atleast_1d(q)))
def route(p,a,b,step=2000): q=np.linspace(a,b,int(round((b-a)/step))+1); return p.P3(q,mid(p,p.m(q)),40.)
F0=H.a['f0']; Lb=B.L
G_=[route(H,1500,F0+3500),route(H,F0+5500,H.a['m1']-5200),route(B,5500,Lb-5200),route(H,H.a['m1']-3000,H.L-1200)]
if BEACH: G_.pop(1)
enpt=b''.join(P_('>4fHBB',*x,11.,0,0,0) for g in G_ for x in g); itpt=b''.join(P_('>4fHH',*x,10.,0,0) for g in G_ for x in g); enph=hd([len(g) for g in G_]); nE=sum(map(len,G_))
# Respawns
yaw=lambda d:float(np.degrees(np.arctan2(d[0],d[1])))
RSP=[(H,r) for r in('start',('s1',10),('f0',-12))]+[(H,r) for r in(('h1',6),('h3',0),('h4',10),('h6',0),('h7',0),('h8',6))]+[(B,r) for r in(('b2',4),('b4',4),('b8',-8),('w0',8),('w1',0),('d0',10),('d1',18),('d3',-16),('g',6),('g2',6),('u0',4),('u1',2),('u2',6))]+[(H,r) for r in(('m1',-2),('t0',0),('t2',0),('t4',6),('t5',6))]
rs=[(p,p.S(r)+(300 if r=='start' else 0)) for p,r in RSP]; jg=[P_('>6fHH',*(p.P3(np.array(q),mid(p,q)[0],70.)),0,yaw(p.tan(q)),0,i,0xffff) for i,(p,q) in enumerate(rs)]
def rsp(p,q): c=[(x,i) for i,(pp,x) in enumerate(rs) if pp is p and x<=q+1]; return max(c)[1] if c else 2
# Checkpoints
def lines(p,a,b,n):
    q=np.linspace(a,b,n); w=(wH if p is H else wB)(p.m(q)); k=np.interp(p.m(q),p.g,p.k); ex=lambda s,wd:np.minimum(900,np.maximum(40,np.where(k*s<0,(1/np.maximum(np.abs(k),1e-7)-wd)*.55,900)))
    # k>0 = Rechtskurve (z zeigt nach unten): Innenseite rechts
    return q,p.pt(q,w[:,0]+ex(1,w[:,0])),p.pt(q,-w[:,1]-ex(-1,w[:,1]))
def seg(A,D,i0,i1): return A[i0:i1][:,[0,2]],D[i0:i1][:,[0,2]]
def out(L,R,a=900,b=900): d=(L-R)/np.linalg.norm(L-R,axis=1)[:,None]; return L+d*a,R-d*b
CG=[]
q,l,r=lines(H,0,F0-1200,9); j=np.linspace(0,len(Uf[0])*.62,5).round().astype(int); ul,ur=out(Uf[0][j][:,[0,2]],Uf[1][j][:,[0,2]],700,300); CG.append((np.r_[q,Uf[2][j]],np.r_[l,ul],np.r_[r,ur],[H]*14))
def branch(p,a,b,n,side):
    q,l,r=lines(p,a,b,n); w=(wH if p is H else wB)(p.m(q))
    for i,x in enumerate(q):    # nahe den Spitzen nicht in den Nachbarweg ragen
        e=min(900,40+.25*(x-a)) if p is H else min(900,40+.25*(x-a)); g=min(900,40+.25*(b-x))
        if p is H: l[i]=p.pt(x,w[i,0]+min(e,np.linalg.norm(l[i]-p.at(x))-w[i,0])); r[i]=p.pt(x,-w[i,1]-min(g,np.linalg.norm(r[i]-p.at(x))-w[i,1]))
        else: r[i]=p.pt(x,-w[i,1]-min(e,np.linalg.norm(r[i]-p.at(x))-w[i,1])); l[i]=p.pt(x,w[i,0]+min(g,np.linalg.norm(l[i]-p.at(x))-w[i,0]))
    return q,l,r,[p]*n
CG.append(branch(H,F0+GFH+250,H.a['m1']-GMH-250,24,1)); CG.append(branch(B,GF+250,Lb-GM-250,46,1))
j=np.linspace(len(Um[0])*.38,len(Um[0])-1,6).round().astype(int); ul,ur=out(Um[0][j][:,[0,2]],Um[1][j][:,[0,2]]); q,l,r=lines(H,H.a['m1']+2600,H.L-2800,16); CG.append((np.r_[Um[2][j],q],np.r_[ul,l],np.r_[ur,r],[H]*22))
KEY={(0,0):0,(0,6):1,(len(CG)-1,1):2,(len(CG)-1,9):3,(len(CG)-1,17):4}; ck=b''; nC=0; cnt=[]
if BEACH: CG.pop(1); KEY={(0,0):0,(0,6):1,(1,8):2,(1,20):3,(1,34):4,(2,4):5,(2,14):6}
for gi,(q,l,r,ps) in enumerate(CG):
    n=len(q); cnt.append(n)
    for i in range(n): ck+=P_('>4f',*l[i],*r[i])+P_('>4b',rsp(ps[i],q[i]),KEY.get((gi,i),-1),nC+i-1 if i else -1,nC+i+1 if i<n-1 else -1)
    nC+=n
ckph=hd(cnt)
# Itemboxen
BOX=[(H,('f0',3),[-1700,-850,0,850,1700]),(H,('h8',0),[-1600,-550,550,1600]),(B,('b8',7),[-1500,-500,500,1500]),(B,('u1',2),[-1500,-500,500,1500]),(B,('d1',6),[-1800,-600,600,1800]),(B,('b4',-6),[-1200,0,1200]),(H,('t4',3),[-1500,-500,500,1500])]
if BEACH: BOX=[x for x in BOX if x[1][0]!='h8']
gobj=b''; ng=0; BOXP=[]
for p,r,vs in BOX:
    for v in vs: q=p.m(p.S(r)); x=p.P3(np.array(q),mid(p,q)[0]+v,150.); BOXP.append(x); gobj+=P_('>HH9fH8HH',101,0,*x,0,yaw(p.tan(q)),0,1,1,1,0xffff,*[0]*8,7); ng+=1
# Kameras: Zielkamera und drei Fahrten (Vulkan/Tunnel, Dschungel, Startbogen) wie im Video
def cp(p,r,v,h): q=p.S(r); return p.P3(np.array(p.m(q)),np.array(float(v)),float(h))
CAMS=json.loads(json.dumps([0]))and[((cp(H,('h8',-8),-3200,3800),cp(H,('h9',-6),-3600,2500)),(cp(H,('t0',4),5500,3000),cp(H,('t1',10),3000,1500))),((cp(B,('b8',-4),0,2300),cp(B,('w0',10),-300,1700)),(cp(B,('w0',12),0,1000),cp(B,('w1',10),0,700))),((cp(H,('start',-56),1200,4300),cp(H,('start',-24),300,1500)),(cp(H,('start',10),-300,1500),cp(H,('start',14),0,1300)))]
poti=came=b''; TIME=170.; e=cp(H,('start',-8),700,900); came+=P_('>4B3H2B15f',0,255,0,255,0,30,0,0,0,*e,0,0,0,85,40,-30,-1,550,-5,1,0,0)
for i,((p0,p1),(q0,q1)) in enumerate(CAMS): s=int(round(np.linalg.norm(p1-p0)/TIME)); poti+=P_('>HBB',2,0,0)+P_('>3fHH',*p0,s,0)+P_('>3fHH',*p1,s,0); came+=P_('>4B3H2B15f',5,i+2 if i<2 else 255,0,i,0,0,int(np.linalg.norm(q1-q0)/TIME*100)&0xffff,0,0,*p0,0,0,0,45,45,*q0,*q1,TIME)
sq=H.L-560.; st=H.P3(np.array(sq),mid(H,sq)[0],10.); ktpt=P_('>6fhH',*st,0,yaw(H.tan(sq)),0,-1,0)
SEC=[('KTPT',1,0,ktpt),('ENPT',nE,0,enpt),('ENPH',len(G_),0,enph),('ITPT',nE,0,itpt),('ITPH',len(G_),0,enph),('CKPT',nC,0,ck),('CKPH',len(cnt),0,ckph),('GOBJ',ng,0,gobj),('POTI',3,6,poti),('AREA',0,0,b''),('CAME',4,0x0101,came),('JGPT',len(rs),0,b''.join(jg)),('CNPT',0,0,b''),('MSPT',0,0,b''),('STGI',1,0,bytes.fromhex('0301000100ffffff4b000000'))]
body=b''; off=[]
for t,n,x,d in SEC: off.append(len(body)); body+=t.encode()+P_('>HH',n,x)+d
open(f'{ARC}/course.kmp','wb').write(b'RKMD'+P_('>IHHI',16+60+len(body),15,76,0x9d8)+P_('>15I',*off)+body)
# ================================================================ Packen
shutil.copy(f'{REF}/itembox.brres',ARC); shutil.copytree(f'{REF}/posteffect',f'{ARC}/posteffect')
r=subprocess.run([f'{BIN}/wszst','CREATE',ARC,'-d',f'{WORK}/beginner_course.szs','-o','--szs'],capture_output=True,text=True); print(r.stdout[-300:],r.stderr[-300:])
print('SZS',os.path.getsize(f'{WORK}/beginner_course.szs'),'entpackt',sum(os.path.getsize(os.path.join(d,f)) for d,_,fs in os.walk(ARC) for f in fs),'ENPT',nE,'CKPT',nC,'Boxen',ng)
