"""Aufbauten: goldene Tore, Banner, Schilder, Zipper, Rampen, Lavasaeulen, Fontaenen, Dino, Pterodactylen."""
import math
import numpy as np
from track import *
BONES=[('course',-1,(0,0,0))]; ANIM={}
def bone(n,p,t): BONES.append((n,p,tuple(float(x) for x in t))); return len(BONES)-1
NF=240
def frame(q):
    """Ursprung, vor, links bei Bogenlaenge q (v=0, Fahrbahnhoehe)"""
    t=LINE.tan(q); return P3(np.array(q),np.array(0.),height(q)),np.array([t[0],0,t[1]]),np.array([t[1],0,-t[0]])
UP=np.array([0,1,0.])
SUN=np.array([.35,.85,.4])/np.linalg.norm([.35,.85,.4])
def facet(P,col,amb=.62):
    """Farbe je Dreieck nach Normalenrichtung"""
    n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); n/=np.linalg.norm(n,axis=1)[:,None]+1e-9; l=amb+(1-amb)*(.5+.5*n@SUN); return np.clip(np.array(col)*l[:,None],0,1)[:,None].repeat(3,1)
def prism(mat,poly,axis,col,uvs=1.0,bn=0,amb=.62,kcl=False):
    """poly (4,3) Viereck, entlang axis (3,) ausgezogen; Kachelbild je Seite"""
    A=np.asarray(poly,float); B=A+np.asarray(axis); F=[A[::-1],B]+[np.stack([A[i],A[(i+1)%4],B[(i+1)%4],B[i]]) for i in range(4)]
    for f in F:
        T=f[[0,1,2,0,2,3]].reshape(2,3,3); 
        c=np.cross(f[1]-f[0],f[2]-f[0]); 
        if c@(f.mean(0)-(A.mean(0)+B.mean(0))/2)<0: T=T[:,[0,2,1]]
        uv=np.array([[0,1],[uvs,1],[uvs,0],[0,0]],float)[[0,1,2,0,2,3]].reshape(2,3,2)
        if c@(f.mean(0)-(A.mean(0)+B.mean(0))/2)<0: uv=uv[:,[0,2,1]]
        M.tri(mat,T,uv,facet(T,col,amb),bn)
        if kcl: K.tri(WALL,T)

# ---------------------------------------------------------------- goldene Steintore
def arch(q,w,h,sh,col,mid=None,t=520,d=520):
    o,f,l=frame(q); o=o-f*d*.6-UP*60
    pt=lambda v,y:o+l*v+UP*y
    I=[(w,0),(w,h*sh),(0,h),(-w,h*sh),(-w,0)]; O=[(w+t,0),(w+t*1.05,h*sh+t*.45),(0,h+t*1.2),(-w-t*1.05,h*sh+t*.45),(-w-t,0)]
    for i in range(4):
        n=2 if i in(1,2) else 2
        for k in range(n):
            g=lambda L_,u:(L_[i][0]*(1-u)+L_[i+1][0]*u,L_[i][1]*(1-u)+L_[i+1][1]*u); a,b=k/n+.004,(k+1)/n-.004
            prism('block',[pt(*g(I,a)),pt(*g(O,a)),pt(*g(O,b)),pt(*g(I,b))],f*d,col,kcl=i in(0,3))
    if mid:
        for k in range(4):
            y0,y1=h*k/4+6,h*(k+1)/4-6; prism('block',[pt(mid,y0),pt(-mid,y0),pt(-mid,y1),pt(mid,y1)],f*(d-60),np.array(col)*(.8 if k>1 else .92),kcl=k<2)
arch(S('gate'),2700,2950,.60,(1,1,.95),mid=600)
arch(S(('arch',-1)),2150,2750,.68,(1,1,.95))

# ---------------------------------------------------------------- Start: Banner, Seile, Ziellinie
o,f,l=frame(S('start')); xs=np.linspace(-1,1,13); c=o+f*120
for sgn in(1,-1):
    top=np.stack([c-f*sgn*6-l*x*2280*sgn+UP*(2620-260*(1-x*x)) for x in xs]); bot=top-UP*760+np.stack([f*60*(1-x*x) for x in xs])
    G=np.stack([top,bot],1); u=(xs+1)/2; M.grid('banner',G,np.stack([np.stack([u,u*0],-1),np.stack([u,u*0+1],-1)],1),np.full((13,2,3),.98 if sgn>0 else .8))
for s_ in(1,-1):
    for dy in(0,-760):
        a=c+l*s_*2280+UP*(2620+dy); b=c+l*s_*2750+UP*(2620+dy*.8+260); w=UP*22; M.quads('plain',a[None]-w,a[None]+w,b[None]+w,b[None]-w,*[np.zeros((1,2))]*4,*[np.full((1,3),(.75,.12,.08))]*4)
v=np.linspace(-11.4,11.4,9)*SCALE; G=np.stack([P3(np.full(9,S('start')+x),v,height(S('start')+x)+7) for x in(0,150)]); M.grid('plain',G,np.zeros((2,9,2)),np.full((2,9,3),(.96,.90,.80)))

# ---------------------------------------------------------------- Bodenfelder
def strip(mat,q,v,hw,ln,rise=0,flag=ZIP,reps=1,rows=3,wrap=1):
    s=np.linspace(q,q+ln,rows); V=np.array([v+hw,v-hw]); y=np.stack([height(s)+12+rise*(s-q)/ln]*2,1); P=P3(np.repeat(s[:,None],2,1),np.repeat(V[None],rows,0),y); r=(s-q)/ln*reps
    M.grid(mat,P,np.stack([np.stack([np.zeros(rows),1-r],-1),np.stack([np.full(rows,wrap),1-r],-1)],1),np.ones((rows,2,3))); K.grid(flag,P,up=(0,1,0))
    if rise:
        gr=P.copy(); gr[...,1]=height(s)[:,None]-20
        for j in(0,1): 
            G=np.stack([P[:,j],gr[:,j]],1); M.grid('cave',G,G[...,[0,1]]/T2,np.full((rows,2,3),.55)); K.grid(WALL,G); K.grid(WALL,G[::-1])
        G=np.stack([P[-1],gr[-1]]); M.grid('cave',G,G[...,[0,1]]/T2,np.full((2,2,3),.45))
ZIPS=[(('gate',5),7.6),(('gate',5),-7.6),(('up0',1),0),(('r1',2),10.6),(('r1',6),-10.4),(('r6',4),10.2),(('r6',4),-11),('cany',0),(('f1',-6),-7.5),(('f4',9),5),('cave2',0)]
for r,v in ZIPS: strip('zipper',S(r),v*SCALE,520,1250)
strip('jump',S(('r2',5.6)),0,1500,1050,rise=250,flag=RAMP,wrap=3)
strip('jump',S(('crest',2.0)),0,2250,900,rise=0,flag=HOP,wrap=4)

# ---------------------------------------------------------------- Sternringe (DKR-Zipper der Originalstrecke)
def ring(r,v,R=900,y=760):
    o,f,l=frame(S(r)); c=o+l*v*SCALE+UP*y+f*560; a=c-l*R*-1; q=[c+l*R+UP*R,c-l*R+UP*R,c-l*R-UP*R,c+l*R-UP*R]
    M.quads('ring',*[x[None] for x in q],*[np.array([u]) for u in((0,0),(1,0),(1,1),(0,1.))],*[np.ones((1,3))]*4)
for r,v in ZIPS: 
    if r in(('r1',2),('r1',6),('f1',-6),('f4',9),('r6',4)): ring(r,v)

# ---------------------------------------------------------------- Pfeilschilder
def sign(c,rt,w,h):
    q=[c-rt*w+UP*h,c+rt*w+UP*h,c+rt*w-UP*h,c-rt*w-UP*h]; M.quads('sign',*[x[None] for x in q],*[np.array([u]) for u in((0,0),(1,0),(1,1),(0,1.))],*[np.ones((1,3))]*4)
I=ISL[0]; o,f,l=frame(S(('t1',-2))); c=P3(np.array(I['s']-1500),np.array(I['v']+900),height(I['s'])+1650); d=c-o; d[1]=0; d/=np.linalg.norm(d); sign(c-d*650,np.array([-d[2],0,d[0]]),900,450)
for r,vv in((('room',2),-12.2),(('r5',4),-15),(('r6',6),-15),(('dino',-9),-9.6)):
    o,f,l=frame(S(r)); sign(o+l*vv*SCALE+UP*820,(-l-f*.35)/1.06,620,310)
    for k in(-1,1): 
        b=o+l*vv*SCALE+(-l-f*.35)*k*180-UP*20; prism('plain',[b-l*30,b+l*30,b+l*30+f*60,b-l*30+f*60],UP*640,(.45,.24,.10))

# ---------------------------------------------------------------- Lavasaeulen (Decke -> Lava)
def column(q,v,R=300,top=None):
    y1=height(q)+(top or 3450); y0=lava_y(q)-20; th=np.linspace(0,2*np.pi,11); rows=[]
    for h,r in((0,1.5),(.06,1.0),(.30,.8),(.62,1.0),(.82,1.9),(1,3.4)):
        c=P3(np.array(q),np.array(v),y0*(1-h)+y1*h); rows.append(np.stack([c+np.array([math.cos(t)*r*R,0,math.sin(t)*r*R])*(1+.12*math.sin(3*t+1)) for t in th]))
    P=np.stack(rows); h=np.array([0,.06,.3,.62,.82,1]); C=np.array([1,1,.98,.92,.80,.62])[:,None,None]*np.array([1,.97,.92]); M.grid('lavafall',P,np.stack([np.tile(np.linspace(0,2,11),(6,1)),np.tile(-h[:,None]*1.6,(1,11))],-1),np.broadcast_to(C,P.shape))
for r,v,R in((('tunout',9),10,300),(('fork0',4),20,240),(('r1',8),.6,330),(('r5',6),.3,320),(('r7',3),0,280),(('pool',-2),7,240)): column(S(r),v*SCALE,R)
# Lavavorhaenge an den Waenden
def curtain(r,side,wb,wt,H,mat='lavafall'):
    q=S(r); s=next(z for z in SECS if z['a']<=q<=z['b'] or z['a']<=q+L<=z['b']); pr=lambda x:profile(s,np.array([x]),side)[0]
    rows=[]; hs=np.array([0,.35,.72,1.0])
    for j in range(4):
        w=wb*(1-hs[j])+wt*hs[j]; x=np.linspace(-w,w,5); p=np.stack([pr(q+a)[j] for a in x]); bulge=np.array([0,90,130,90,0]); lat=p[:,0]-80-bulge-(260 if j==0 else 60 if j==1 else 0); rows.append(P3(q+x,lat*side,height(q+x)+np.where(j==0,-330,p[:,1]*(1 if j<3 else 1.02)+40*(j==3))))
    P=np.stack(rows); M.grid(mat,P,np.stack([np.tile(np.linspace(0,wb/900,5),(4,1)),np.tile(hs[:,None]*(1.6 if mat=='lava' else -2),(1,5))],-1),np.ones_like(P))
curtain(('f0',9),1,1300,560,0,'lava'); curtain(('f4',4),-1,1350,600,0,'lava'); curtain(('f2',-9),-1,850,380,0,'lava'); curtain(('f4',-1),1,850,380,0,'lava')
curtain(('river0',17),-1,520,300,0); curtain(('room',3),1,600,330,0)
# kleine Lavabecken am Fuss der beiden Felswasserfaelle auf festem Boden
for r,sd in((('f2',-9),-1),(('f4',-1),1)):
    q=S(r); s=SECS[8]; w=widths(s,np.array([q]))[0 if sd>0 else 1][0]; th=np.linspace(0,2*np.pi,15); c=P3(np.array(q),np.array(sd*(w-250)),height(q)+16)
    R1=np.stack([P3(q+np.cos(th)*950,sd*(w-250)+np.sin(th)*620,height(q+np.cos(th)*950)+15)]); R0=np.repeat(c[None],15,0)[None]; G=np.concatenate([R0,R1]); M.grid('lava',G,G[...,[0,2]]/2300,np.ones_like(G)); K.grid(FALL,G,up=(0,1,0))

# ---------------------------------------------------------------- Lavafontaenen (animiert, halbtransparent)
FNT=[(('room2',0),9.5,0),(('fork1',2),22,90),(('r1',-1),1,40),(('r2',-9),-.5,150),(('r5',1),0,200),(('r7',8),-.5,100),(('f1',2),10,30),(('f3',10),-7,170)]
for i,(r,v,ph) in enumerate(FNT):
    p=P3(np.array(S(r)),np.array(v*SCALE),lava_y(S(r))); b=bone(f'Fount{i}',0,p); hh,ww=1500,520
    for a in(0,math.pi/2):
        d=np.array([math.cos(a),0,math.sin(a)])*ww; Q=[-d+UP*hh,d+UP*hh,d,-d]; M.quads('plume',*[x[None] for x in Q],*[np.array([u]) for u in((0,0),(1,0),(1,1),(0,1.))],*[np.ones((1,3))]*4,bone=b)
    ks=[(k,p[1]-1600+1750*max(0,math.sin(math.pi*((k+ph)%120)/80)) if (k+ph)%120<80 else p[1]-1600) for k in range(0,NF+1,8)]; ANIM[f'Fount{i}']=dict(r=(0,0,0),t=(p[0],ks,p[2]))

# ---------------------------------------------------------------- Figuren
def tube(cs,rs,mat='plain',col=(1,1,1),bn=0,n=9,sq=None,belly=None,amb=.55,capends=True):
    """Schlauch durch Punkte cs mit Radien rs (rx,ry)"""
    cs=np.asarray(cs,float); th=np.linspace(0,2*np.pi,n+1); rows=[]
    for i,c in enumerate(cs):
        t=cs[min(i+1,len(cs)-1)]-cs[max(i-1,0)]; t/=np.linalg.norm(t); s=np.cross(UP,t); s/=np.linalg.norm(s) if np.linalg.norm(s)>.05 else 1; 
        if np.linalg.norm(np.cross(UP,t))<=.05: s=np.array([1.,0,0])
        u=np.cross(t,s); rx,ry=rs[i] if np.ndim(rs[i]) else (rs[i],rs[i]); rows.append(c+np.outer(np.cos(th),s)*rx+np.outer(np.sin(th),u)*ry)
    P=np.stack(rows); a,b,c_,d=P[:-1,:-1],P[1:,:-1],P[1:,1:],P[:-1,1:]; r=lambda x:x.reshape(-1,3); T=np.concatenate([np.stack([r(a),r(b),r(c_)],1),np.stack([r(a),r(c_),r(d)],1)])
    if capends:
        for k in(0,-1): cc=P[k][:-1].mean(0); T=np.concatenate([T,np.stack([np.repeat(cc[None],n,0),P[k][:-1],P[k][1:]],1)])
    ax=np.array([cs[np.argmin(((cs-t.mean(0))**2).sum(1))] for t in T]); nn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); fl=(nn*(T.mean(1)-ax)).sum(1)<0; T[fl]=T[fl][:,[0,2,1]]
    nn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); nn/=np.linalg.norm(nn,axis=1)[:,None]+1e-9
    # weiche Schattierung je Ecke
    cv=T-np.array([cs[np.argmin(((cs-p)**2).sum(1))] for p in T.reshape(-1,3)]).reshape(T.shape); cv/=np.linalg.norm(cv,axis=2)[...,None]+1e-9
    li=amb+(1-amb)*(.5+.5*cv@SUN); C=np.array(col)*li[...,None]
    if belly is not None: k=(nn@np.array(belly[0]))>belly[1]; C[k]=np.array(belly[2])*li[k][...,None]
    M.tri(mat,T,np.zeros((3,2)),np.clip(C,0,1),bn)
def eye(c,r,d,bn):
    tube([c-d*r*.5,c,c+d*r*.7],[r*.5,r,r*.55],col=(1,1,1),bn=bn,n=7,amb=.9); tube([c+d*r*.62,c+d*r*.95],[r*.45,r*.3],col=(.05,.05,.05),bn=bn,n=6,amb=1)
# --- Dino (gruener Langhals mit hellem Bauch) – schaut den Fahrern entgegen
GR,WH=(.20,.96,.46),(.96,.95,.88); q=S(('dino',4)); o,f,l=frame(q); base=o-l*9.4*SCALE-UP*10; Fd=-f*.92+l*.39; Fd/=np.linalg.norm(Fd); Sd=np.cross(UP,Fd); sc=1.2
W=lambda x,y,z:base+(Sd*x+UP*y+Fd*z)*sc
tube([W(0,800,-820),W(0,840,-640),W(0,890,-330),W(0,930,30),W(0,930,350),W(0,980,580),W(0,1000,700)],[(150,170),(330,330),(490,470),(540,500),(470,440),(300,320),(120,160)],col=GR,belly=(-UP*.8+Fd*.6,.55,WH),n=12,amb=.62)
tube([W(0,850,-560),W(40,680,-900),W(130,430,-1300),W(270,230,-1700),W(400,170,-2000)],[(330,310),(230,215),(140,130),(65,60),(8,8)],col=GR,n=9,amb=.62)
for x in(-1,1):
    for z in(-430,330): tube([W(x*300,1000,z*.85),W(x*390,760,z),W(x*430,380,z+25),W(x*450,120,z+45),W(x*455,-20,z+55)],[(150,170),(215,250),(175,190),(210,225),(235,250)],col=GR,n=9,amb=.62)
for z,y in((-560,1240),(-330,1370),(-90,1440),(150,1440),(380,1380)): tube([W(0,y-170,z),W(0,y+40,z-20)],[100,14],col=(.98,.86,.22),n=5)
nk=W(0,1060,480); b=bone('DinoNeck',0,nk); N=lambda x,y,z:(Sd*x+UP*y+Fd*z)*sc
tube([N(0,-230,-60),N(0,60,160),N(0,380,290),N(0,720,370),N(0,1000,420)],[(330,330),(265,265),(190,200),(165,165),(160,160)],col=GR,bn=b,belly=(Fd,.50,WH),n=10,amb=.62)
tube([N(0,1010,190),N(0,1110,300),N(0,1130,470),N(0,1060,690),N(0,990,900),N(0,960,1010)],[(90,90),(235,225),(265,235),(235,185),(200,140),(110,80)],col=GR,bn=b,n=11,amb=.62)
for x in(-1,1): eye(N(x*150,1290,560),105,(Fd*.86+Sd*x*.40+UP*.18)/.97,b); tube([N(x*75,1065,960),N(x*78,1075,1010)],[30,16],col=(.05,.25,.10),bn=b,n=5); tube([N(x*70,1400,560),N(x*225,1330,560)],[34,26],col=(.10,.55,.24),bn=b,n=5)
kk=np.linspace(0,NF,17); ANIM['DinoNeck']=dict(r=([(k,5*math.sin(2*math.pi*k/NF)*Sd[0]) for k in kk],[(k,16*math.sin(2*math.pi*k/NF)) for k in kk],[(k,5*math.sin(2*math.pi*k/NF)*Sd[2]) for k in kk]),t=tuple(nk))
th=np.linspace(0,2*np.pi,9); wl=np.stack([W(0,0,0)+np.array([math.cos(t)*800,-150,math.sin(t)*800]) for t in th]); w2=np.stack([wl,wl+UP*2500]); T=np.concatenate([np.stack([w2[0,:-1],w2[1,1:],w2[0,1:]],1),np.stack([w2[0,:-1],w2[1,:-1],w2[1,1:]],1)]); nn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); fl=(nn*(T.mean(1)-W(0,800,0))).sum(1)<0; T[fl]=T[fl][:,[0,2,1]]; K.tri(WALL,T)
# --- Pterodactylen (violett), kreisend
PU,PU2=(.52,.12,.62),(.78,.36,.82)
def ptero(i,r,v,h,R,dirn,ph,flap):
    c=P3(np.array(S(r)),np.array(v*SCALE),height(S(r))+h); g=bone(f'Ptero{i}',0,c)
    tube([(0,0,-330),(0,20,-120),(0,30,120),(0,70,280)],[(25,20),(95,85),(105,95),(50,50)],col=PU,bn=g,n=7); tube([(0,90,260),(0,130,370),(0,105,520),(0,80,760)],[(50,50),(80,75),(55,45),(8,8)],col=PU,bn=g,n=6); tube([(0,170,380),(0,300,190)],[(30,45),(6,8)],col=PU,bn=g,n=5)
    for x in(-1,1): eye(np.array([x*62,160,420.]),24,np.array([x,.1,.3]),g)
    k=np.arange(0,NF+1,15); a=dirn*2*np.pi*k/NF+ph
    ANIM[f'Ptero{i}']=dict(r=(0,[(x,-math.degrees(y)+(0 if dirn>0 else 180)) for x,y in zip(k,a)],-14*dirn),t=([(x,c[0]+R*math.cos(y)) for x,y in zip(k,a)],[(x,c[1]+160*math.sin(4*np.pi*x/NF)) for x in k],[(x,c[2]+R*math.sin(y)) for x,y in zip(k,a)]))
    for x,n in((1,'L'),(-1,'R')):
        w=bone(f'Wing{n}{i}',g,(x*70,55,60)); p=np.array([(0,0,190),(x*520,60,260),(x*1250,20,-60),(x*820,0,-90),(x*430,-10,-190),(0,0,-170)],float); T=np.stack([p[[0,1,5]],p[[1,4,5]],p[[1,3,4]],p[[1,2,3]]]); C=np.stack([[PU,PU,PU2],[PU,PU2,PU2],[PU,PU2,PU2],[PU,PU2,PU2]]); M.tri('plain',T,np.zeros((3,2)),C,w)
        kk=np.linspace(0,NF,flap*4+1); ANIM[f'Wing{n}{i}']=dict(r=(0,0,[(float(z),x*(8+27*math.sin(2*np.pi*flap*z/NF))) for z in kk]),t=(x*70,55,60))
ptero(0,('t2',-3),-3,2100,1900,1,0,6); ptero(1,('t3',0),-12,2700,1500,-1,2,8); ptero(2,('cany2',0),0,2500,1100,1,1,6); ptero(3,('f3',0),0,2700,2100,-1,4,7); ptero(4,('r2',0),0,2350,1300,1,3,8)
