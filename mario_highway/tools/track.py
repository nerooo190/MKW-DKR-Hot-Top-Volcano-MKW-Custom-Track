"""Streckenfuehrung von Mario Highway / Mario Beach. Grundriss aus der Minikarte des Videos (Pixel), 1 px = SCALE Einheiten.
Zwei Wege: H = Rundkurs ueber den Highway, B = Abzweig ueber den Beach (Gabelung nach der Startgeraden, Einmuendung vor dem Tunnel)."""
import os, sys, math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
SCALE=190.; CX,CY=275.,325.
W2=lambda x,y:np.array([(x-CX)*SCALE,(y-CY)*SCALE])
HP=[('start',224,209),('s1',253,231),('s2',293,254.5),('f0',318,268.5),('f1',338,282),('h0',350.5,297),('h1',350,315),('h2',336,330.5),('h3',312,342),('h4',280,349.5),('h5',247,349.5),('h6',217,338),('x',190,323),('h7',167,308.5),
 ('h8',143,288.5),('h9',123,264),('m0',105,238.5),('m1',87,214),('t0',74.5,192),('t1',76,173),('t2',92,159.5),('t3',118,155.5),('t4',149,164),('t5',182,183)]
BP=[('f0',318,268.5),('b0',343,281.5),('b1',366,295),('b2',388,312),('b3',409,334),('b4',432,355),('b5',456,367),('b6',478.5,380),('b7',478.5,402),('b8',449,418),('w0',404,437),('w1',362,460),('d0',330,475),('d1',292,479.5),('d2',253,464),('d3',213,437),('g',197,425),('g1',177,408),('g2',165,387),
 ('g3',169,362),('u0',179.5,338),('x',187.5,314),('u1',187,292),('u2',172,273.5),('u3',148,257),('n0',124,240),('m1',87,214)]
class Path:
    def __init__(s,pts,closed,parent=None):
        s.closed=closed; P=np.array([W2(x,y) for _,x,y in pts]); Q=np.vstack([P,P[:1]]) if closed else P
        u=np.r_[0,np.cumsum(np.hypot(*np.diff(Q,axis=0).T)**.5)]; bc='periodic' if closed else ((1,parent.dirat(pts[0][0])),(1,parent.dirat(pts[-1][0])))
        if not closed: k=[np.hypot(*(Q[1]-Q[0]))**.5,np.hypot(*(Q[-1]-Q[-2]))**.5]; bc=((1,bc[0][1]*k[0]),(1,bc[1][1]*k[1]))
        cs=CubicSpline(u,Q,bc_type=bc); uu=np.linspace(0,u[-1],60001); C=cs(uu); d=np.r_[0,np.cumsum(np.hypot(*np.diff(C,axis=0).T))]; s.L=d[-1]
        s.a={n:float(np.interp(u[i],uu,d)) for i,(n,_,_) in enumerate(pts)}; s.g=np.linspace(0,s.L,int(s.L/40)+1); s.xy=cs(np.interp(s.g,d,uu))
        if parent:   # Anfang und Ende exakt auf dem Hauptweg
            for a0,sg,n in((parent.a[pts[0][0]],1,0),(parent.a[pts[-1][0]],-1,1)):
                e=s.g if n==0 else s.L-s.g; w=np.clip(e/5200,0,1); w=(w*w*(3-2*w))[:,None]; s.xy=s.xy*w+parent.at(a0+sg*e)*(1-w)
            d=np.r_[0,np.cumsum(np.hypot(*np.diff(s.xy,axis=0).T))]; s.a={k:float(np.interp(v,s.g,d)) for k,v in s.a.items()}; s.L=d[-1]; g=np.linspace(0,s.L,int(s.L/40)+1); s.xy=np.stack([np.interp(g,d,s.xy[:,i]) for i in(0,1)],-1); s.g=g
        t=np.gradient(s.xy,s.g,axis=0); 
        if closed: t[0]=t[-1]=(s.xy[1]-s.xy[-2])
        s.t=t/np.hypot(*t.T)[:,None]; th=np.unwrap(np.arctan2(s.t[:,1],s.t[:,0])); s.k=np.gradient(gaussian_filter1d(th,8,mode='nearest'),s.g)
    def m(s,q): return np.mod(q,s.L) if s.closed else np.clip(q,0,s.L)
    def at(s,q): q=s.m(np.asarray(q,float)); return np.stack([np.interp(q,s.g,s.xy[:,i]) for i in(0,1)],-1)
    def tan(s,q): q=s.m(np.asarray(q,float)); t=np.stack([np.interp(q,s.g,s.t[:,i]) for i in(0,1)],-1); return t/np.linalg.norm(t,axis=-1,keepdims=True)
    def dirat(s,n): return s.tan(s.a[n])
    def S(s,r):
        if isinstance(r,(int,float)): return float(r)
        if isinstance(r,str): return s.a[r]
        return s.a[r[0]]+r[1]*SCALE
    def pt(s,q,v): q=np.asarray(q,float); v=np.asarray(v,float); t=s.tan(q); return s.at(q)+np.stack([t[...,1],-t[...,0]],-1)*v[...,None]
    def P3(s,q,v,dy=0.): xy=s.pt(q,v); y=s.y(q)+dy; return np.stack([xy[...,0],np.broadcast_to(y,xy.shape[:-1]),xy[...,1]],-1)
    def table(s,rows,smooth=0):
        x=np.array([s.S(r[0]) for r in rows]); y=np.array([r[1:] for r in rows],float)
        if s.closed: x=np.mod(x,s.L); i=np.argsort(x,kind='stable'); x,y=x[i],y[i]; x=np.r_[x-s.L,x,x+s.L]; y=np.concatenate([y]*3); g=np.arange(-s.L*.3,s.L*1.3,60)
        else: assert (np.diff(x)>=0).all(),x; g=np.arange(-6000,s.L+6000,60)
        Y=np.stack([gaussian_filter1d(np.interp(g,x,y[:,i]),smooth/60,mode='nearest') if smooth else np.interp(g,x,y[:,i]) for i in range(y.shape[1])],-1)
        f=lambda q:np.stack([np.interp(s.m(q),g,Y[:,i]) for i in range(Y.shape[1])],-1); return (lambda q:f(q)[...,0]) if y.shape[1]==1 else f
    def near(s,p): return float(s.g[np.argmin(((s.xy-np.asarray(p,float)[[0,-1]])**2).sum(1))])
H=Path(HP,True); B=Path(BP,False,H)
# ---------------------------------------------------------------- Hoehen
hH=H.table([('t4',1500),(('t5',8),1500),(('start',6),1420),('s1',1700),('s2',3000),('f0',3350),('f1',3400),('h2',3600),('h5',3700),('x',3500),('h7',3050),('h8',2550),('h9',2100),('m0',1800),('m1',1600),('t0',1500)],1500)
_b=B.table([('f0',3350),(('b0',10),3380),('b2',2350),(('b3',2),1150),('b4',1050),('b5',1350),('b7',1450),('w0',1250),('w1',1150),(('d0',4),650),('d2',560),('g',600),('g2',640),('x',700),('u1',900),('u2',1250),('u3',1750),('n0',1900),('m1',1600)],1100)
H.y=hH; ss=lambda x:(lambda t:t*t*(3-2*t))(np.clip(x,0,1))
FKL,MGL=9000.,8500.    # so weit teilen sich beide Wege die Hoehe
def hB(q):
    q=np.asarray(q,float); a=ss((q-FKL*.75)/5000); e=B.L-q; b=ss((e-MGL*.9)/5500); y=_b(q); y=y*a+hH(H.a['f0']+q)*(1-a); return y*b+hH(H.a['m1']-e)*(1-b)
B.y=hB
# ---------------------------------------------------------------- Breiten: halbe Gesamtbreite links/rechts, davon Gruenstreifen links/rechts
wH=H.table([('start',3050,2450,1500,350),('s1',2900,2450,1100,350),('s2',2800,2500,500,350),('f0',2700,2600,400,450),('h0',2800,2900,400,700),('h1',3100,2700,800,500),('h3',3100,2500,1100,380),('h5',2900,2500,900,380),('x',2700,2500,600,380),('h8',2700,2500,500,380),('m0',2700,2500,500,380),('t0',2900,2600,650,450),('t3',2900,2600,650,450),('t4',3000,2500,900,400),('t5',3050,2450,1300,350)])
wB=B.table([('f0',2700,2600,400,450),('b1',2500,2500,350,350),('b3',2450,2450,330,330),('b5',2900,2500,800,420),('b6',3150,2600,1100,600),('b8',2800,2500,700,380),(('w0',-3),2500,2500,380,380),(('w0',0),2450,2450,0,0),('w1',2450,2450,0,0),(('d0',-3),2600,2600,0,0),(('d0',3),3300,3000,0,0),('d2',3300,3000,0,0),(('g',-4),2600,2600,0,0),(('g',2),2500,2600,350,500),('g2',2600,2700,400,700),('u0',2500,2650,350,650),('u1',2500,2600,350,600),('n0',2500,2500,380,380),('m1',2700,2500,380,380)])
# ---------------------------------------------------------------- Netz-Sammler
class Mesh:
    def __init__(s): s.m={}
    def tri(s,mat,P,UV,C,bone=0):
        P=np.asarray(P,float).reshape(-1,3,3); n=len(P); UV=np.broadcast_to(np.asarray(UV,float),(n,3,2)); C=np.broadcast_to(np.asarray(C,float),(n,3,3)); k=np.linalg.norm(np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]),axis=1)>50
        if k.any(): s.m.setdefault((mat,bone),[]).append((P[k],UV[k],C[k]))
    def grid(s,mat,P,UV,C,bone=0):
        f=lambda X:[x.reshape(-1,X.shape[-1]) for x in(X[:-1,:-1],X[1:,:-1],X[1:,1:],X[:-1,1:])]; C=np.broadcast_to(np.asarray(C,float),P.shape); UV=np.broadcast_to(np.asarray(UV,float),P.shape[:2]+(2,))
        t=lambda X:(lambda a,b,c,d:np.concatenate([np.stack([a,b,c],1),np.stack([a,c,d],1)]))(*f(X)); s.tri(mat,t(P),t(UV),t(C),bone)
    def quad(s,mat,q,uv=((0,0),(1,0),(1,1),(0,1)),c=(1,1,1),bone=0):
        q=np.asarray(q,float); uv=np.asarray(uv,float); c=np.broadcast_to(np.asarray(c,float),(4,3)); i=[[0,1,2],[0,2,3]]; s.tri(mat,q[i],uv[i],c[i],bone)
class KCL:
    def __init__(s): s.g={}
    def tri(s,flag,P): P=np.asarray(P,float).reshape(-1,3,3); s.g.setdefault(flag,[]).append(P[np.linalg.norm(np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]),axis=1)>200])
    def grid(s,flag,P,up=None):
        """up: Richtung (3,) oder je Zeile (n,3), zu der die Vorderseite zeigen soll"""
        a,b,c,d=[x.reshape(-1,3) for x in(P[:-1,:-1],P[1:,:-1],P[1:,1:],P[:-1,1:])]; T=np.concatenate([np.stack([a,b,c],1),np.stack([a,c,d],1)])
        if up is not None:
            up=np.asarray(up,float); r=np.tile(up,(len(T),1)) if up.ndim==1 else np.tile(np.repeat(up[:-1],P.shape[1]-1,0),(2,1)); fl=(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])*r).sum(1)<0; T[fl]=T[fl][:,[0,2,1]]
        s.tri(flag,T)
ROAD,HOP,ZIP,WALL,FALL=0x0000,0x2000,0x0006,0x000c,0x0010
SAND,WOOD=0x0020,0x0080   # normale Fahrbahn, nur anderer Klang/Staub
M=Mesh(); K=KCL(); UP=np.array([0,1,0.]); SUN=np.array([.45,.80,-.35]); SUN/=np.linalg.norm(SUN)
SECT=[]    # Querschnitte aller Teilstuecke (fuer KMP, Minimap, Gelaende)
def stations(p,a,b,extra=()):
    q=[a]
    while q[-1]<b-1: k=abs(np.interp(p.m(q[-1]+300),p.g,p.k)); q.append(q[-1]+np.clip(.17/max(k,1e-6),430,1150))
    q=np.array(q); q=a+(q-a)*(b-a)/(q[-1]-a); 
    for e in extra:
        if a+50<e<b-50: q[np.argmin(np.abs(q[1:-1]-e))+1]=e
    return np.unique(q)
def tb(rows): return rows
def section(A,D,q,gl,gr,style,wl,wr,cl=None,cr=None,capw=None,deck=True,name='',hop=None):
    """Teilstueck zwischen linker Kante A und rechter Kante D (n,3); wl/wr = Bandenart (oder None)"""
    n=len(q); W=np.linalg.norm(D-A,axis=1); u=(D-A)/W[:,None]; at=lambda x:A+u*np.broadcast_to(x,(n,))[:,None]; one=np.ones(n)
    SECT.append(dict(A=A,D=D,q=q,name=name,wl=wl,wr=wr)); v=q
    def strip(mat,x0,x1,uv,c0=1.,c1=1.,dy=0.):
        P=np.stack([at(x0),at(x1)],1)+np.array([0,dy,0]); M.grid(mat,P,uv,np.stack([np.ones((n,3))*c0,np.ones((n,3))*c1],1))
    uvw=lambda x0,x1,w,l,off=0:np.stack([np.stack([(np.broadcast_to(x0,(n,))-off)/w,-v/l],-1),np.stack([(np.broadcast_to(x1,(n,))-off)/w,-v/l],-1)],1)
    if style in('road','troad'):
        ln=95.; cb=330.; yel=(.98,.80,.12) if style=='road' else (.10,.55,.55)
        CL=cb*(np.zeros(n) if cl is None else cl); CR=cb*(np.zeros(n) if cr is None else cr); L0,L1,L2=gl,gl+CL,gl+CL+ln; R0,R1,R2=W-gr,W-gr-CR,W-gr-CR-ln
        g=.80 if style=='road' else .52
        strip('green',one*0,L0,uvw(0,L0,2600,1500),g,1. if style=='road' else .6); strip('green',R0,W,uvw(R0,W,2600,1500),1. if style=='road' else .6,g)
        for a,b,c in((L0,L1,CL),(R1,R0,CR)):
            if c.max()>1: M.grid('curb',np.stack([at(a),at(b)],1),np.stack([np.stack([v/1300,0*v],-1),np.stack([v/1300,0*v+1],-1)],1),1.)
        strip('plain',L1,L2,np.zeros((n,2,2)),yel,yel); strip('plain',R2,R1,np.zeros((n,2,2)),yel,yel); mid=(L2+R2)/2
        if style=='road': strip('road',L2,mid,uvw(L2,mid,2600,2600,mid),.90,1.); strip('road',mid,R2,uvw(mid,R2,2600,2600,mid),1.,.90)
        else: strip('troad',L2,R2,np.stack([np.stack([0*v,-v/3600],-1),np.stack([0*v+1,-v/3600],-1)],1),.85,.95)
    elif style=='wood':
        nv=3
        for k in range(nv): strip('wood',W*k/nv,W*(k+1)/nv,uvw(W*k/nv,W*(k+1)/nv,2700,1900),.86 if k==0 else 1.,.86 if k==nv-1 else 1.)
    elif style=='sand':
        nv=4
        for k in range(nv): strip('sand',W*k/nv,W*(k+1)/nv,uvw(W*k/nv,W*(k+1)/nv,2300,2300),.86 if k==0 else (.97 if k%2 else 1.),.86 if k==nv-1 else (1. if k%2 else .97))
    # Kollision
    G=np.stack([A,(A+D)/2,D],1); hp=np.zeros(n,bool) if hop is None else np.array([(q>=h0-1)&(q<=h1+1) for h0,h1 in hop]).any(0)
    for j in range(n-1): K.grid(HOP if hp[j] and hp[j+1] else {'wood':WOOD,'sand':SAND}.get(style,ROAD),G[j:j+2],up=UP)
    # Banden
    t=np.gradient((A+D)/2,axis=0); t[:,1]=0; t/=np.linalg.norm(t,axis=1)[:,None]
    for E,sg,w in((A,-1,wl),(D,1,wr)):
        if w is None: continue
        o=u*sg; o=o*np.array([1,0,1]); cap=np.full(n,2600.) if capw is None else capw
        K.grid(WALL,np.stack([E-UP*120,E+UP*cap[:,None]],1),up=-o)
        if w=='none': continue
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(E,axis=0),axis=1))]
        if w=='fence':
            for y0,y1 in((250,350),(470,560)): M.grid('plain',np.stack([E+o*30+UP*y1,E+o*30+UP*y0],1),0.,(.72,.46,.16))
            for j in range(0,n):
                c=E[j]+o[j]*60; b=t[j]*45; M.quad('plain',[c-b+UP*640,c+b+UP*640,c+b-UP*60,c-b-UP*60],c=[(.85,.62,.28)]*2+[(.52,.32,.10)]*2)
            continue
        if w=='rail': M.grid('plain',np.stack([E+o*20+UP*330,E+o*20+UP*250],1),0.,(.95,.88,.25)); [M.quad('plain',[E[j]-t[j]*25+UP*330,E[j]+t[j]*25+UP*330,E[j]+t[j]*25-UP*20,E[j]-t[j]*25-UP*20],c=(.95,.92,.55)) for j in range(n)]; continue
        ht,th=370.,170.; per=1500. if w!='bred' else 1150.; f=np.round(d[-1]/per)/d[-1]*d*(1 if sg<0 else -1)
        col=np.array([1.,1,1]) if style!='troad' else np.array([.62,.58,.66])
        pr=[E+UP*0,E+o*30+UP*ht,E+o*th+UP*ht,E+o*(th+20)-UP*430]
        M.grid(w,np.stack(pr[1::-1],1),np.stack([np.stack([f,0*f],-1),np.stack([f,0*f+1],-1)],1),np.stack([np.ones((n,3))*col,np.ones((n,3))*col*.86],1))
        tc=dict(barrier=(.98,.74,.20),bred=(.98,.96,.94),bblue=(.36,.46,.96))[w]; M.grid('plain',np.stack(pr[1:3],1),0.,np.array(tc)*col)
        M.grid('plain',np.stack(pr[2:4],1),0.,np.stack([np.ones((n,3))*np.array((.93,.93,.96))*col,np.ones((n,3))*np.array((.50,.54,.90))*col],1))
    if deck:
        ex=190*u*np.array([1,0,1]); a=A-(ex if wl else 0)-UP*430; b=D+(ex if wr else 0)-UP*430; M.grid('plain',np.stack([a,(a+b)/2-UP*160,b],1),0.,np.stack([np.ones((n,3))*np.array(c) for c in((.42,.46,.84),(.30,.33,.70),(.42,.46,.84))],1))
def edges(p,q,w): r=w(q); return p.P3(q,r[:,0]),p.P3(q,-r[:,1]),r[:,2],r[:,3]
def cap_under(q):
    """Wandhoehe des Beach-Weges unter der Highway-Bruecke"""
    out=np.full(len(q),2600.)
    for i,x in enumerate(q):
        p=B.P3(np.array(x),np.array(0.)); s=H.near(p); d=np.hypot(*(H.at(s)-p[[0,2]])); dy=H.y(s)-p[1]
        if B.S('g3')<x<B.S('u1') and d<7000 and dy>900: out[i]=min(2600.,dy-650)
    return out
# ---------------------------------------------------------------- Gabelung und Einmuendung
def gore(sgn):
    """Trennspitze = Schnittpunkt der inneren Fahrbahnkanten; liefert die Wegstrecken (H, B) ab/bis zur Verzweigung"""
    e=np.arange(2500,17000,30.); h=(H.a['f0'] if sgn>0 else H.a['m1'])+sgn*e; b=(0. if sgn>0 else B.L)+sgn*e
    P=H.pt(h,wH(h)[:,0] if sgn>0 else -wH(h)[:,1]); Q=B.pt(b,-wB(b)[:,1] if sgn>0 else wB(b)[:,0]); out=[]
    for i in range(len(P)-1):
        r=P[i+1]-P[i]; d=Q[1:]-Q[:-1]; w=Q[:-1]-P[i]; c=r[0]*d[:,1]-r[1]*d[:,0]+1e-9; t=(w[:,0]*d[:,1]-w[:,1]*d[:,0])/c; u=(w[:,0]*r[1]-w[:,1]*r[0])/c; k=np.where((t>=0)&(t<1)&(u>=0)&(u<1))[0]
        out+=[(e[i],e[j]) for j in k if abs(e[i]-e[j])<6000]
    return max(out,key=lambda x:x[0]) if sgn>0 else max(out,key=lambda x:x[0])
(GFH,GF),(GMH,GM)=gore(1),gore(-1); print('Spitzen: Gabelung %.0f/%.0f, Einmuendung %.0f/%.0f, Laengen H %.0f B %.0f'%(GFH,GF,GMH,GM,H.L,B.L))
def union(sgn,gh,gb):
    t=np.linspace(0,1,max(6,int(max(gh,gb)/650)+1)); t=t if sgn>0 else t[::-1]; qh=(H.a['f0'] if sgn>0 else H.a['m1'])+sgn*t*gh; qb=(0 if sgn>0 else B.L)+sgn*t*gb; a,b=edges(H,qh,wH),edges(B,qb,wB)
    return (b[0],a[1],qh,b[2],a[3],(b[1][-1]+a[0][-1])/2) if sgn>0 else (a[0],b[1],qh,a[2],b[3],(a[1][0]+b[0][0])/2)
sc=lambda q,rs:np.array([any(a<=x<=b for a,b in rs) for x in q],float)
SH=lambda *r:H.S(r[0] if len(r)==1 else r); SB=lambda *r:B.S(r[0] if len(r)==1 else r)
fH0,fH1=H.a['f0'],H.a['f0']+GFH; mH0,mH1=H.a['m1']-GMH,H.a['m1']
TUN=(H.S(('m1',7)),H.S(('t4',-6)))
def runH(a,b,style,wl,wr,cl=(),cr=(),tip0=None,tip1=None,**k):
    q=stations(H,a,b,k.pop('extra',())); A,D,gl,gr=edges(H,q,wH)
    if tip0 is not None: A=A.copy(); A[0]=tip0
    if tip1 is not None: D=D.copy(); D[-1]=tip1
    section(A,D,q,gl,gr,style,wl,wr,sc(q%H.L,cl),sc(q%H.L,cr),**k); return q
def runB(a,b,style,wl,wr,cl=(),cr=(),tip0=None,tip1=None,**k):
    q=stations(B,a,b,k.pop('extra',())); A,D,gl,gr=edges(B,q,wB)
    if tip0 is not None: D=D.copy(); D[0]=tip0
    if tip1 is not None: A=A.copy(); A[-1]=tip1
    section(A,D,q,gl,gr,style,wl,wr,sc(q,cl),sc(q,cr),capw=cap_under(q),**k); return q
Uf=union(1,GFH,GF); Um=union(-1,GMH,GM)
CLH=[(H.S(('t4',2)),H.S(('start',-1))),(H.S('h1'),H.S('h3')),(H.S('h5'),H.S('x'))]; CRH=[(H.S(('t4',-4)),H.S(('t5',-10))),(H.S(('f1',4)),H.S(('h2',4))),(H.S('h4'),H.S('h7'))]
runH(H.a['m1'],TUN[0],'road','barrier','bblue',CLH,CRH,name='H',deck=False)
runH(TUN[0],TUN[1],'troad','barrier','rail',name='H',deck=False)
runH(TUN[1],H.L,'road','barrier','barrier',CLH,CRH,name='H',deck=True)
runH(0,fH0,'road','barrier','barrier',CLH,CRH,name='H',deck=True)
section(Uf[0],Uf[1],Uf[2],Uf[3],Uf[4],'road','bblue','barrier',cr=sc(Uf[2],CRH),name='F')
h2=H.S('h3'); h3=H.S('h7')
runH(fH1,h2,'road','bred','barrier',CLH,CRH,tip0=Uf[5],name='H2'); runH(h2,h3,'road','bred','barrier',CLH,CRH,name='H2'); runH(h3,mH0,'road','barrier','barrier',CLH,CRH,tip1=Um[5],name='H2')
CLB=[(B.S(('b8',-2)),B.S(('w0',-8))),(B.S(('g',3)),B.S(('g1',6)))]; CRB=[(B.S('b5'),B.S('b7')),(B.S('g1'),B.S('g3'))]; HOPS=[(B.S(('b0',9)),B.S(('b0',13)))]
w0,w1,d1=B.S('w0'),B.S(('d0',-3)),B.S(('g',-3))
runB(GF,w0,'road','bblue','bblue',CLB,CRB,tip0=Uf[5],name='B',hop=HOPS,extra=HOPS[0]); runB(w0,w1,'wood','fence','fence',name='B',deck=False); runB(w1,d1,'sand','bred','bred',name='B',deck=False)
runB(d1,B.L-GM,'road','bblue','bblue',CLB,CRB,tip1=Um[5],name='B')
section(Um[0],Um[1],Um[2],Um[3],Um[4],'road','barrier','bblue',name='U',deck=True)
for U,i in((Uf,-1),(Um,0)):   # Zwickel zwischen letztem gemeinsamen Querschnitt und Trennspitze
    t=np.stack([U[0][i],U[1][i],U[5]]); K.tri(ROAD,t if np.cross(t[1]-t[0],t[2]-t[0])[1]>0 else t[[0,2,1]]); M.tri('road',t,t[:,[0,2]]/2600,.96); M.tri('plain',t-UP*430,0.,(.36,.40,.78))
