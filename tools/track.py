"""Geometrie von Hot Top Volcano. Der Grundriss stammt aus der Minikarte des N64-Videos
(Koordinaten in Minikarten-Pixeln), 1 px = SCALE Spieleinheiten."""
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
SCALE=225.0; CX,CY=108.0,155.0
STEP=520.0

# Streckenmitte in Fahrtrichtung (Minikarten-Pixel)
PTS=[('start',174,78),('mouth',174,68),('t1',170,55),('t2',161,46.5),('t3',148,42.5),('gate',129,41.5),('tun',112,41.5),('tunout',98,42.5),
 ('room',86,45),('room2',76.5,53),('fork0',72,64),('fork1',71,76),('fork2',71,88),('fork3',68.5,100),('pool',62.5,110.5),('up0',54,118),('up1',44.5,124.5),
 ('crest',37.5,133),('drop',35,144),('river0',35,158),('r1',35.5,180),('r2',36.5,203),('r3',37,225),('r4',37.5,241),('r5',42,257),('r6',52,271),('r7',67,280.5),
 ('r8',84,284),('door',99,282.5),('door2',110.5,278),('cany',122,269),('cany2',132,257),('dino',139,243),('f0',142.5,228),('f1',143,212),('f2',141.5,196),
 ('f3',140,180),('f4',140.5,163),('f5',145,147),('arch',151.5,131.5),('cave1',159.5,116),('cave2',167,101),('cave3',172,89)]
IDX={n:i for i,(n,_,_) in enumerate(PTS)}

class Line:
    def __init__(s):
        P=np.array([[(x-CX)*SCALE,(y-CY)*SCALE] for _,x,y in PTS]); Q=np.vstack([P,P[:1]])
        u=np.r_[0,np.cumsum(np.hypot(*np.diff(Q,axis=0).T)**.5)]
        cs=CubicSpline(u,Q,bc_type='periodic'); uu=np.linspace(0,u[-1],40001); C=cs(uu)
        d=np.r_[0,np.cumsum(np.hypot(*np.diff(C,axis=0).T))]; s.L=d[-1]
        s.anchor={n:np.interp(u[i],uu,d) for n,i in IDX.items()}
        n=int(s.L/40); s.g=np.linspace(0,s.L,n+1); uq=np.interp(s.g,d,uu); s.xy=cs(uq)
        t=cs(uq,1); s.t=t/np.hypot(*t.T)[:,None]
        th=np.unwrap(np.arctan2(s.t[:,1],s.t[:,0])); s.k=np.gradient(th,s.g)
    def at(s,q):
        q=np.mod(q,s.L); return np.stack([np.interp(q,s.g,s.xy[:,i]) for i in (0,1)],-1)
    def tan(s,q):
        q=np.mod(q,s.L); t=np.stack([np.interp(q,s.g,s.t[:,i]) for i in (0,1)],-1); return t/np.linalg.norm(t,axis=-1,keepdims=True)
    def near(s,p):
        """Bogenlaenge des naechsten Mittellinienpunkts zu Weltpunkt p"""
        return float(s.g[np.argmin(((s.xy-np.asarray(p)[[0,2]])**2).sum(1))])
    def pt(s,q,v):
        """v>0 = links der Fahrtrichtung"""
        q=np.asarray(q,float); v=np.asarray(v,float); t=s.tan(q); return s.at(q)+np.stack([t[...,1],-t[...,0]],-1)*v[...,None]
LINE=Line(); L=LINE.L
def S(ref):
    """'name' oder ('name',px-Versatz) -> Bogenlaenge"""
    if isinstance(ref,(int,float)): return float(ref)
    if isinstance(ref,str): return LINE.anchor[ref]
    return LINE.anchor[ref[0]]+ref[1]*SCALE

def table(rows,smooth=0):
    x=np.array([S(r[0]) for r in rows]); y=np.array([r[1:] if len(r)>2 else r[1] for r in rows],float)
    x=np.mod(x,L); i=np.argsort(x,kind='stable'); assert (np.diff(x)<0).sum()<=1,x; x,y=x[i],y[i]
    X=np.r_[x-L,x,x+L]; Y=np.concatenate([y,y,y])
    if smooth:
        g=np.arange(-L/2,1.5*L,60); yy=gaussian_filter1d(np.interp(g,X,Y),smooth/60)
        return lambda q:np.interp(np.mod(q,L),g,yy)
    if y.ndim==1: return lambda q:np.interp(np.mod(q,L),X,Y)
    return lambda q:np.stack([np.interp(np.mod(q,L),X,Y[:,i]) for i in range(y.shape[1])],-1)

# Hoehenprofil der Fahrbahn
height=table([('start',2050),(('mouth',4),2050),('t2',1560),('gate',1500),('tun',1500),('tunout',1300),('room2',1200),('pool',1200),(('up0',-2),1200),
 ('up1',2250),(('crest',-2),2850),(('crest',4),2850),(('drop',6),1250),('river0',1200),('r8',1200),('door2',1260),('cany2',1750),('dino',1800),('f1',1500),('f4',1450),('arch',1900),('cave2',2050),('cave3',2050)],smooth=700)
lava_y=lambda q:height(q)-330

# ---------------------------------------------------------------- Rauschen
_r=np.random.default_rng(11); _G=_r.standard_normal((64,64,8))
def vnoise(x,y,sc,ch=0):
    x=np.asarray(x)/sc; y=np.asarray(y)/sc; x0=np.floor(x).astype(int); y0=np.floor(y).astype(int); fx=x-x0; fy=y-y0; fx=fx*fx*(3-2*fx); fy=fy*fy*(3-2*fy)
    g=lambda i,j:_G[i%64,j%64,ch]
    return (g(x0,y0)*(1-fx)+g(x0+1,y0)*fx)*(1-fy)+(g(x0,y0+1)*(1-fx)+g(x0+1,y0+1)*fx)*fy

# ---------------------------------------------------------------- Netz-Sammler
class Mesh:
    def __init__(s): s.m={}
    def tri(s,mat,P,UV,C,bone=0):
        """P (n,3,3), UV (n,3,2), C (n,3,3) Farben 0..1"""
        P=np.asarray(P,float).reshape(-1,3,3); n=len(P); UV=np.broadcast_to(np.asarray(UV,float),(n,3,2)); C=np.broadcast_to(np.asarray(C,float),(n,3,3))
        ar=np.linalg.norm(np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]),axis=1); k=ar>50
        s.m.setdefault((mat,bone),[]).append((P[k],UV[k],C[k]))
    def quads(s,mat,A,B,Cc,D,ua,ub,uc,ud,ca,cb,cc,cd,bone=0):
        st=lambda *x:np.stack([np.broadcast_to(np.asarray(i,float),x[0].shape if hasattr(x[0],'shape') else np.shape(i)) for i in x],1)
        s.tri(mat,np.concatenate([st(A,B,Cc),st(A,Cc,D)]),np.concatenate([st(ua,ub,uc),st(ua,uc,ud)]),np.concatenate([st(ca,cb,cc),st(ca,cc,cd)]),bone)
    def grid(s,mat,P,UV,C,bone=0,flip=False):
        """Punktgitter (a,b,3)"""
        f=lambda X:(X[:-1,:-1],X[1:,:-1],X[1:,1:],X[:-1,1:]); r=lambda X:[x.reshape(-1,x.shape[-1]) for x in f(X)]
        a,u,c=r(P),r(UV),r(C)
        if flip: a,u,c=a[::-1],u[::-1],c[::-1]
        s.quads(mat,*a,*u,*c,bone=bone)
class KCL:
    def __init__(s): s.g={}
    def tri(s,flag,P):
        P=np.asarray(P,float).reshape(-1,3,3); ar=np.linalg.norm(np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]),axis=1); s.g.setdefault(flag,[]).append(P[ar>200])
    def grid(s,flag,P,up=None):
        a,b,c,d=P[:-1,:-1],P[1:,:-1],P[1:,1:],P[:-1,1:]; r=lambda x:x.reshape(-1,3)
        T=np.concatenate([np.stack([r(a),r(b),r(c)],1),np.stack([r(a),r(c),r(d)],1)])
        if up is not None:
            n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); fl=(n@np.array(up,float) if np.ndim(up)==1 else (n*up(T.mean(1))).sum(1))<0; T[fl]=T[fl][:,[0,2,1]]
        s.tri(flag,T)

ROAD,HOP,ZIP,RAMP,WALL,FALL=0x0000,0x2000,0x0006,0x2007,0x000c,0x0010
M=Mesh(); K=KCL()

# ---------------------------------------------------------------- Abschnitte
# Breiten in px: (links, rechts); cave: hw = Wandhoehe, hc = Deckenhoehe, pk = Spitzdach-Anteil
def sec(a,b,kind,w,floor,wall,tint,hw=1800,hc=3300,pk=.72,amb=.62,ns=None,ch=None): return dict(a=a,b=b,kind=kind,w=table(w),floor=floor,wall=wall,tint=tint,hw=hw,hc=hc,pk=pk,amb=amb,ch=ch or [])
RED=(1.0,.52,.42); DRED=(.72,.22,.16); OR=(1,1,1); YEL=(1.0,.95,.78)
def ch(rows): return table([(r[0],r[1]*SCALE,r[2]*SCALE) for r in rows])
Z=.01
SECS=[
 sec(('arch',1),('mouth',-3+L/SCALE),'cave',[('arch',11,11),('cave1',12,12),('cave2',13,13),('cave3',12,12),('start',11.5,11.5),('mouth',11.5,11.5)],'ground','cave',OR,hw=1500,hc=3900,amb=.72),
 sec(('mouth',-3),('gate',0),'open',[('mouth',13,18),('t1',8.5,27),('t2',8.5,31),('t3',11,27),('gate',14,16)],'ground','canyon',YEL,amb=.62),
 sec(('gate',0),('tunout',-3),'cave',[('gate',12.5,12.5),('tun',12,12),('tunout',12,12)],'ground','cave',OR,hw=1300,hc=2700,pk=.45,amb=.42),
 sec(('tunout',-3),('fork3',7),'cave',[('tunout',17,13),('room',19,13.5),('room2',17,14),('fork0',24,14),('fork1',30,16),('fork2',30,16),('fork3',24,14),('pool',18,13)],'ledge','cave',OR,hw=1700,hc=3700,amb=.57,
     ch=[ch([('tunout',8,0),(('tunout',2),9,Z),(('tunout',5),9.5,4.4),('room',10.5,5.5),('room2',9,5.5),('fork0',15,4.5),('fork1',22.5,4),('fork2',22.5,4),('fork3',17.5,4),(('fork3',3),12.5,4.4),(('fork3',7),8,4.6)])]),
 sec(('fork3',7),('drop',7),'cave',[('fork3',24,14),('pool',18,13),('up0',14,12.5),('up1',12.5,12.5),('crest',12.5,12.5),('drop',13,13)],'ledge','cave',OR,hw=1700,hc=3500,amb=.63,
     ch=[ch([(('fork3',7),8,4.6),(('pool',-1),6.5,5),(('pool',2.5),6,4.6),(('pool',4.2),6,0),('drop',0,0)])]),
 sec(('drop',7),('door',-1),'cave',[('crest',12.5,12.5),('drop',13,13),('river0',15.5,15.5),('r4',15.5,15.5),('r5',14.5,16),('r7',14.5,16),('door',15.5,15.5)],'ledge','cave',OR,hw=1700,hc=3600,amb=.55,
     ch=[ch([('river0',0,0),(('river0',13),0,0),(('river0',15),0,3.6),('r1',1,5.4),(('r2',-6),-.6,5.4),(('r2',-1),0,4),('r2',0,0),(('r2',10),0,0),(('r2',11),0,4),('r3',0,5),(('r3',1.5),0,4),(('r3',2.5),0,0),
          (('r4',6),0,0),(('r4',7.5),0,4),('r5',0,5.4),('r6',.5,5.6),('r7',0,5.4),('r8',-.8,5),(('door',-9),-.8,4),(('door',-7.5),-.8,0),('door',0,0)])]),
 sec(('door',-1),('door2',6),'cave',[('door',8.5,8.5),('door2',8.5,8.5)],'ground','cave',(.8,.62,.55),hw=1700,hc=2700,pk=.05,amb=.40),
 sec(('door2',6),('dino',-4),'open',[('door2',10,10),('cany',9.5,10),('cany2',10,12),('dino',12,17)],'ground','cave',DRED,amb=.50),
 sec(('dino',-4),('arch',-1),'open',[('cany2',10,12),('dino',12,17),('f0',17,20),('f1',24,21),('f2',22,19),('f3',16,15),('f4',21,18),('f5',18,16),('arch',12.5,12.5)],'ground','cave',RED,amb=.60,
     ch=[ch([('f0',17,0),(('f0',2),17,0),(('f0',3),16,5.5),('f1',12,8),(('f1',10),3.5,7),(('f2',-3.5),.5,5),(('f2',-2.2),0,0),(('f2',13),-3.5,0),(('f2',14.5),-4,4.4),(('f3',6),-6,6.6),('f4',-9.5,7.8),(('f4',7),-10,6.4),(('f4',11),-11,3.8),(('f4',12.5),-11.5,0),('arch',-11.5,0)])]),
 sec(('arch',-1),('arch',1),'cave',[('arch',9.5,9.5)],'ground','cave',OR,hw=1700,hc=3300,pk=.25,amb=.7),
]
def srange(s):
    a,b=S(s['a']),S(s['b']); 
    while b<=a: b+=L
    return a,b
SECS[0]['a'],SECS[0]['b']=S(('arch',1)),S(('mouth',-3))+L
for s in SECS[1:]: s['a'],s['b']=srange(s)

# Felsinseln in (s,v): Mitte, Halblaenge, Halbbreite, Hoehe, Profil [(h-Anteil, Faktor)], Wand
ISL=[dict(s=S(('t2',2)),v=-15.5*SCALE,a=1350,b=1050,p=2.4,h=4300,prof=[(0,1.45),(.16,1.40),(.17,1.05),(.5,.80),(.8,1.0),(1,1.22)],mat='canyon',tint=YEL,cap=True),
     dict(s=(S(('gate',3))+S(('tunout',-3)))/2,v=0,a=(S(('tunout',-3))-S(('gate',3)))/2,b=560,p=8,h=2700,prof=[(0,1.35),(.18,1),(.62,1),(1,2.1)],mat='cave',tint=(.8,.75,.7),cap=False,lon=0),
     dict(s=S('fork2')-700,v=4.6*SCALE,a=3100,b=1500,p=4,h=3900,prof=[(0,1),(.5,.96),(1,1.08)],mat='cave',tint=OR,cap=False)]
def island_v(q,isl,k=1.0):
    """Halbbreite der Insel bei s=q (0 = ausserhalb)"""
    d=(q-isl['s']+L/2)%L-L/2; x=np.clip(1-np.abs(d/(isl['a']*k))**isl['p'],0,1); return isl['b']*k*x**(1/isl['p'])

def widths(s,q): w=s['w'](q)*SCALE; return w[...,0],w[...,1]
def wall_jit(q,h,side): return 190*vnoise(q,h*1.3+side*9000,1500,0)+90*vnoise(q,h+side*5000,620,1)

# ---- Lavapunkte fuer die Beleuchtung
LAVA=[]
for s in SECS:
    q=np.arange(s['a'],s['b'],260)
    for c in s['ch']:
        r=c(q); k=r[:,1]>300
        for f in(-.7,0,.7): 
            xy=LINE.pt(q[k],r[k,0]+f*r[k,1]); LAVA.append(np.c_[xy[:,0],lava_y(q[k]),xy[:,1]])
LAVA=np.concatenate(LAVA); _kd=cKDTree(LAVA)
def shade(P,tint,amb,up=0.0,top=None):
    """eingebackenes N64-artiges Vertexlicht: Grundton, Lavaglut, grobes Fleckenmuster"""
    P=np.asarray(P,float); f=P.reshape(-1,3); d=_kd.query(f*np.array([1,.8,1]) if 0 else f,k=6)[0]; g=np.exp(-(d/1500)**1.2).mean(1)
    n=vnoise(f[:,0]+f[:,1]*.7,f[:,2]-f[:,1]*.5,2300,2)*.27+vnoise(f[:,0],f[:,2]+f[:,1],900,3)*.10
    amb=np.broadcast_to(np.asarray(amb,float)[...,None] if np.ndim(amb)==1 else amb,P.shape[:-1]).reshape(-1); tint=np.asarray(tint,float); tint=np.broadcast_to(tint[:,None],P.shape).reshape(-1,3) if tint.ndim==2 else tint
    l=np.clip(amb*(1+n)+up,.12,1.1)[:,None]*tint
    glow=np.clip(g*1.15,0,1)[:,None]*np.array([.62,.50,.22])
    return np.clip(l+glow,0,1).reshape(P.shape)

SHC=(.10,.03,.02)   # Schattenfarbe (wird mit dem Verlauf der Textur 'shadow' ueberlagert)
def shadow(P,r,lift=14):
    """Schattengitter: P (a,b,3) auf Fahrbahnhoehe, r (a,b) 0 = dunkelster Punkt, 1 = ausgelaufen"""
    r=np.clip(np.broadcast_to(np.asarray(r,float),P.shape[:2]),0,1); M.grid('shadow',P+np.array([0,lift,0]),np.stack([.5+.477*r,np.full(r.shape,.5)],-1),np.full(P.shape,1.)*np.array(SHC))

def stations(a,b,extra=()):
    n=max(2,int(round((b-a)/STEP))+1); q=np.linspace(a,b,n)
    e=[x+L*k for x in extra for k in (0,1) if a+30<x+L*k<b-30]; q=np.unique(np.r_[q,e])
    keep=[0]
    ex=np.array(e) if e else np.array([-1e9])
    for i in range(1,len(q)):
        if q[i]-q[keep[-1]]<140 and i<len(q)-1:
            if np.abs(ex-q[i]).min()<1 and keep[-1]!=0: keep[-1]=i
            continue
        keep.append(i)
    return q[keep]
CHB=[]  # Knickstellen der Lavakanaele
for n,o in (('tunout',2),('tunout',5),('pool',2.5),('pool',4.2),('river0',13),('river0',15),('r2',-1),('r2',0),('r2',10),('r2',11),('r3',1.5),('r3',2.5),('r4',6),('r4',7.5),('door',-9),('door',-7.5),('f0',2),('f0',3),('f2',-3.5),('f2',-2.2),('f2',13),('f2',14.5),('f4',11),('f4',12.5)): CHB.append(S((n,o)))
T1,T2=1700.0,2100.0
def P3(q,v,y): xy=LINE.pt(q,v); return np.stack([xy[...,0],np.broadcast_to(y,xy.shape[:-1]),xy[...,1]],-1)
def uvf(P): return P[...,[0,2]]/T1

def profile(s,q,side):
    """Wandpunkte (n,k,2): (seitlicher Abstand, Hoehe ueber Boden)"""
    wl,wr=widths(s,q); w=wl if side>0 else wr; n=len(q); h=[]
    if s['kind']=='cave':
        hc=s['hc']*(1+.07*vnoise(q,np.zeros(n),2100,4)); hw=np.full(n,s['hw'])
        v=[w,w*1.0,w*.985,w*s['pk']+(1-s['pk'])*w*.35]; y=[np.zeros(n),hw*.5,hw,hw+(hc-hw)*.80]
        if s['pk']<.1: v[3]=w*.55; y[3]=hw+(hc-hw)*.42
    else:
        H=2900+700*vnoise(q,np.full(n,side*7000.),2300,5)+500*vnoise(q,np.full(n,side*3000.),1000,6); H=np.clip(H,1900,4600)
        v=[w,w+130,w+330,w+700]; y=[np.zeros(n),H*.35,H*.72,H]
    out=[]
    for i,(a,b) in enumerate(zip(v,y)):
        j=wall_jit(q,b,side)*(0 if i==0 else 1)*(1 if s['pk']>.5 or s['kind']=='open' else .25)
        out.append(np.stack([a+np.abs(j) if i<3 else a+j,b],-1))
    return np.stack(out,1)

def runs(on):
    """zusammenhaengende Kanalstuecke inkl. je einer Randstation"""
    i=np.where(on)[0]
    if not len(i): return []
    return [(max(0,g[0]-1),min(len(on),g[-1]+2)) for g in np.split(i,np.where(np.diff(i)>1)[0]+1)]
def light(si,q):
    """Grundton und Helligkeit; an Abschnittsgrenzen weich ueberblendet"""
    s=SECS[si]; a=np.full(len(q),s['amb']); t=np.tile(np.array(s['tint'],float),(len(q),1))
    for o,d in((SECS[si-1],q-s['a']),(SECS[(si+1)%len(SECS)],s['b']-q)):
        k=.5*np.clip(1-d/2200,0,1); a=a*(1-k)+o['amb']*k; t=t*(1-k[:,None])+np.array(o['tint'])*k[:,None]
    return a,t
FACE=[]   # Randprofile zum Schliessen der Uebergaenge
for si,s in enumerate(SECS):
    a,b=s['a'],s['b']; q=stations(a,b,CHB); n=len(q); hy=height(q); wl,wr=widths(s,q); aq,tq=light(si,q)
    # --- Boden mit Lavakanal
    edges=[wl]; chans=[]
    for c in s['ch']:
        r=c(q); lo,hi=r[:,0]-r[:,1],r[:,0]+r[:,1]; hi=np.minimum(hi,wl-60); lo=np.maximum(lo,-wr+60); hw0=r[:,1]<1; m=np.clip(r[:,0],-wr+60,wl-60); hi=np.where(hw0,m,hi); lo=np.where(hw0,m,lo)
        jag=vnoise(q,np.full(n,500.),700,7)*110*(r[:,1]>400); hi=hi+jag; lo=lo-vnoise(q,np.full(n,4500.),700,7)*110*(r[:,1]>400); chans.append((hi,lo)); edges+=[hi,lo]
    edges.append(-wr); chon=np.zeros(n,bool)
    for hi,lo in chans: chon|=(hi-lo)>50
    ledge=.05 if s['floor']=='ledge' else 0
    for e in range(0,len(edges),2):
        A,B=edges[e],edges[e+1]; k=max(2,int(np.ceil(np.median(A-B)/1100))); f=np.linspace(0,1,k+1)
        V=A[:,None]*(1-f)+B[:,None]*f; P=P3(np.repeat(q[:,None],k+1,1),V,hy[:,None])
        amb=np.full(P.shape[:2],s['amb']+ledge); edge=np.minimum(np.abs(V-wl[:,None]),np.abs(V+wr[:,None])); up=-.13*np.exp(-edge/500)
        C=shade(P,np.minimum(1,tq*.65+.36) if s['floor']=='ground' else (.96,.84,.66),aq+ledge,up.reshape(-1))
        M.grid(s['floor'],P,uvf(P),C)
        kk=[0,k] if k<4 else [0,k//2,k]
        PK=P[:,kk]
        for i0,i1 in runs(chon): K.grid(ROAD,PK[i0:i1],up=(0,1,0))
    # ohne Lava dazwischen: durchgehende Kollisionsflaeche ohne Mittelnaht
    P=P3(np.repeat(q[:,None],3,1),np.stack([wl,(wl-wr)/2,-wr],1),hy[:,None])
    for j in range(n-1):
        if not (chon[j] or chon[j+1]): K.grid(ROAD,P[j:j+2],up=(0,1,0))
    for hi,lo in chans:
        ly=hy-330; on=(hi-lo)>50; f=np.linspace(0,1,4)
        V=hi[:,None]*(1-f)+lo[:,None]*f; P=P3(np.repeat(q[:,None],4,1),V,ly[:,None]); M.grid('lava',P,P[...,[0,2]]/2300,np.ones_like(P))
        for i0,i1 in runs(on): K.grid(FALL,P[i0:i1,[0,3]]+np.array([0,40,0]),up=(0,1,0))
        for sg,e in((1,hi),(-1,lo)):
            inn=e-sg*np.minimum(260,(hi-lo)*.3); A=P3(q,e,hy); B=P3(q,inn,ly+4); G=np.stack([A,B],1); u=q/1500
            UV=np.stack([np.stack([u,np.zeros(n)],-1),np.stack([u,np.full(n,1.0)],-1)],1); KG=np.stack([P3(q,e,hy-60),P3(q,inn,ly+45)],1)
            for i0,i1 in runs(on): M.grid('crust',G[i0:i1],UV[i0:i1],np.stack([np.full((i1-i0,3),.80),np.ones((i1-i0,3))],1)); K.grid(FALL,KG[i0:i1],up=(0,1,0))
    # --- weicher Schatten am Fuss der Felswaende (nicht ueber Lava)
    for side,w in((1,wl),(-1,wr)):
        W=np.full(n,1150.)
        for hi,lo in chans: W=np.where(hi-lo>50,np.minimum(W,(wl-hi if side>0 else lo+wr)-90),W)
        ok=W>150; W=np.clip(W,0,1150); r0=.40 if s['kind']=='cave' else .22
        P=P3(np.repeat(q[:,None],3,1),np.stack([w+20,w-W*.5,w-W],1)*side,hy[:,None])
        for i0,i1 in runs(ok): shadow(P[i0:i1],[[r0,(1+r0)/2,1]])
    # --- Waende
    ring={}
    for side in(1,-1):
        pr=profile(s,q,side); k=pr.shape[1]; P=P3(np.repeat(q[:,None],k,1),pr[...,0]*side,hy[:,None]+pr[...,1])
        wk=np.concatenate([np.zeros((n,1)),np.cumsum(np.hypot(*np.moveaxis(np.diff(pr,axis=1),-1,0)),1)],1); UV=np.stack([np.repeat(q[:,None],k,1)/T2,-wk/T2],-1)
        rel=np.linspace(0,1,k)[None]*np.ones((n,1)); up=(-.10*rel if s['kind']=='cave' else (.10*(rel-.4))); tint=s['tint']
        # gelblicher Fels rund um Saeule und Tempeltor, sonst dunkelrot (wie im Original)
        if si==1:
            yel=np.clip(1-np.abs(q-S(('t3',6)))/5200,0,1) if side>0 else np.clip((q-S('t2'))/4500,0,1)
            C=shade(P,(1,1,1),aq,up.reshape(-1)); tn=np.array(YEL)*yel[:,None]+np.array([.80,.24,.13])*(1-yel[:,None]); C=C*tn[:,None]
        else: C=shade(P,tq,aq,up.reshape(-1))
        M.grid(s['wall'],P,UV,C,flip=side<0); ring[side]=(P,C)
        nrm=LINE.tan(q); ln=np.stack([nrm[:,1],-nrm[:,0]],-1)*-side
        Q=np.stack([P[:,0]-np.array([0,120,0]),P[:,0]+np.array([0,3000,0])],1)
        T=np.concatenate([np.stack([Q[:-1,0],Q[1:,0],Q[1:,1]],1),np.stack([Q[:-1,0],Q[1:,1],Q[:-1,1]],1)]); nn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); ref=np.tile(ln[:-1],(2,1)); fl=(nn[:,[0,2]]*ref).sum(1)<0; T[fl]=T[fl][:,[0,2,1]]; K.tri(WALL,T)
    # --- Decke
    lP,lC=ring[1]; rP,rC=ring[-1]
    if s['kind']=='cave':
        hc=s['hc']*(1+.07*vnoise(q,np.zeros(n),2100,4)); mid=P3(q,np.zeros(n),hy+hc); G=np.stack([lP[:,-1],mid,rP[:,-1]],1); V=np.stack([wl*.6,wl*0,-wr*.6],1)
        C=shade(G,tq*.95,aq-.14); M.grid(s['wall'],G,np.stack([np.repeat(q[:,None],3,1)/T2,V/T2],-1),C)
        full=lambda i:np.concatenate([lP[i],mid[i][None],rP[i][::-1]]); fc=lambda i:np.concatenate([lC[i],C[i,1][None],rC[i][::-1]])
    else:
        def full(i):
            t=[lP[i][j] for j in range(4)]; r=[rP[i][j] for j in range(4)]
            tl=lP[i][3]*.7+rP[i][3]*.3; tr=lP[i][3]*.3+rP[i][3]*.7; mm=(tl+tr)/2+np.array([0,520,0]); tl=tl+np.array([0,230,0]); tr=tr+np.array([0,150,0])
            return np.array(t[:3]+[tl]+[mm]+[tr]+r[2::-1])
        fc=lambda i:np.concatenate([lC[i],(lC[i][3:4]+rC[i][3:4])/2,rC[i][::-1]])
        # Felsruecken hinter der Kante, damit die Silhouette gegen den Himmel geschlossen ist
        for side,(P,Cc) in ring.items():
            back=P[:,3]+(P[:,3]-P[:,2])*np.array([1,0,1])*3+np.array([0,-900,0]); G=np.stack([P[:,3],back],1); M.grid(s['wall'],G,np.stack([np.repeat(q[:,None],2,1)/T2,np.array([[0,1.]]).repeat(n,0)],-1),np.stack([Cc[:,3]*.9,Cc[:,3]*.5],1))
    FACE.append((full(0),fc(0),full(-1),fc(-1),s,q))
for i in range(len(FACE)):
    A,B=FACE[i-1],FACE[i]; P0,C0,P1,C1=A[2],A[3],B[0],B[1]; sA,sB=A[4],B[4]
    if np.abs(P0-P1).max()<5: continue
    G=np.stack([P0,P1]); wm=[s['wall'] for s in(sA,sB) if s['kind']=='open']; mat=wm[0] if wm else 'cave'
    x=np.linalg.norm((G-G[0,0])[...,[0,2]],axis=-1); UV=np.stack([x/T2,-(G[...,1]-G[0,0,1])/T2],-1); D=np.array([C0,C1])
    dk=np.array(sB['tint'] if sB['kind']=='open' else sA['tint']); D=shade(G,dk,.52)
    if i==2: D=shade(G,YEL,.62)
    if mat=='canyon' and i==1: D=shade(G,(.95,.42,.2),.6)
    M.grid(mat,G,UV,D)
    # Sperrwaende neben schmaleren Durchgaengen
    for a,b in((0,0),(-1,-1)):
        if np.linalg.norm(P0[a]-P1[a])>150:
            g=np.stack([np.stack([P0[a],P1[a]]),np.stack([P0[a],P1[a]])+np.array([0,3000,0])],1); K.grid(WALL,g); K.grid(WALL,g[::-1])

# ---------------------------------------------------------------- Felsinseln
for I in ISL:
    th=np.linspace(0,2*np.pi,25 if I['p']<3 else 29)
    cs,sn=np.cos(th),np.sin(th); r=(np.abs(cs)**I['p']+np.abs(sn)**I['p'])**(-1/I['p']); rows=[]; crow=[]; hb=height(I['s'])
    for h,f in I['prof']:
        q=I['s']+cs*r*I['a']*(1+(f-1)*I.get('lon',.7)*min(1,1500/I['a'])); v=I['v']+sn*r*I['b']*f; y=height(q)*(1-h)+hb*h+h*I['h']
        jit=70*vnoise(q+v,np.full(len(q),h*3000.),900,1); jit[-1]=jit[0]; P=P3(q,v+jit*np.sign(sn)*(h>0),y); rows.append(P)
    P=np.stack(rows); P[:,-1]=P[:,0]; per=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[0],axis=0),axis=1))]; per=per/per[-1]*max(1,round(per[-1]/T2)); hh=np.array([h for h,_ in I['prof']])*I['h']/T2
    UV=np.stack([np.tile(per,(len(P),1)),-np.tile(hh[:,None],(1,len(per)))],-1); C=shade(P,I['tint'],.70 if I['mat']=='canyon' else .60)
    M.grid(I['mat'],P,UV,C)
    # Schatten rund um den Fuss
    lo_=I.get('lon',.7)*min(1,1500/I['a']); k0=I['prof'][0][1]-1; ax=I['a']*(1+k0*lo_),I['b']*(1+k0); w=1500 if I['cap'] else 520; f=np.array([-70.,w*.5,w])
    qs=I['s']+(cs*r)[:,None]*(ax[0]+f); shadow(P3(qs,I['v']+(sn*r)[:,None]*(ax[1]+f),height(qs)),[[.08,.54,1]])
    if I['cap']: 
        c=P[-1].mean(0)+np.array([0,150,0]); m=len(th)-1; M.tri(I['mat'],np.stack([P[-1][:-1],P[-1][1:],np.repeat(c[None],m,0)],1),np.stack([uvf(P[-1][:-1]),uvf(P[-1][1:]),np.repeat(uvf(c)[None],m,0)],1),.8)
    base=P[0]*1.0; w=np.stack([base-np.array([0,150,0]),base+np.array([0,3200,0])])
    # nach aussen gerichtete Kollisionswaende
    T=np.concatenate([np.stack([w[0,:-1],w[0,1:],w[1,1:]],1),np.stack([w[0,:-1],w[1,1:],w[1,:-1]],1)]); nn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])[:,[0,2]]
    x=base[:,[0,2]]; area=np.sum(x[:-1,0]*x[1:,1]-x[1:,0]*x[:-1,1]); d=x[1:]-x[:-1]; out=np.stack([d[:,1],-d[:,0]],-1)*np.sign(area); fl=(nn*np.tile(out,(2,1))).sum(1)<0; T[fl]=T[fl][:,[0,2,1]]; K.tri(WALL,T)
