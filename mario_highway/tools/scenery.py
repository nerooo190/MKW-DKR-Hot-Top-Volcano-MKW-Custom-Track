"""Landschaft und Aufbauten: Meer, Huegel, Vulkan, Tunnel, Dschungel, Strand, Pfeiler, Startbogen, Schilder, Lampen, Schiffe, Ballons, Luftschiff."""
from track import *
BONES=[('course',-1,(0,0,0))]; ANIM={}; NF=480
def bone(n,t,p=0): BONES.append((n,p,tuple(float(x) for x in t))); return len(BONES)-1
rng=np.random.default_rng(5); px=lambda x,y,h=0.:np.array([(x-CX)*SCALE,h,(y-CY)*SCALE])
def lit(n,amb=.62): return amb+(1-amb)*np.clip(.45+.62*(n@SUN),0,1)
def gnorm(P):
    a,b=np.gradient(P,axis=0),np.gradient(P,axis=1); n=np.cross(a,b); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; return n
def surf(mat,P,uv,col=(1,1,1),amb=.62,up=True,bn=0):
    n=gnorm(P); n=n*np.sign(n[...,1:2]+1e-9) if up else n; M.grid(mat,P,uv,np.clip(lit(n,amb)[...,None]*np.asarray(col,float),0,1),bn)
def facet(P,col,amb=.6,c=None):
    n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]); n/=np.linalg.norm(n,axis=1)[:,None]+1e-9; 
    if c is not None: n*=np.where((n*(P.mean(1)-c)).sum(1)<0,-1,1)[:,None]
    return np.clip(np.asarray(col,float)*lit(n,amb)[:,None],0,1)[:,None].repeat(3,1)
def box(c,ax,ay,az,col,mat='plain',bn=0,amb=.6):
    """Quader um c mit Halbachsen"""
    c,ax,ay,az=[np.asarray(x,float) for x in(c,ax,ay,az)]; 
    for n,u,v in((ax,ay,az),(ay,az,ax),(az,ax,ay)):
        for s in(1,-1): q=np.stack([c+s*n+u+v,c+s*n-u+v,c+s*n-u-v,c+s*n+u-v]); T=q[[0,1,2,0,2,3]].reshape(2,3,3); M.tri(mat,T,np.array([(0,0),(1,0),(1,1),(0,0),(1,1),(0,1)],float).reshape(2,3,2),facet(T,col,amb,c),bn)
def tube(cs,rs,col=(1,1,1),bn=0,n=8,mat='plain',amb=.6,cols=None,caps=True,uvn=(1,1)):
    cs=np.asarray(cs,float); th=np.linspace(0,2*np.pi,n+1); R=[]
    for i,c in enumerate(cs):
        t=cs[min(i+1,len(cs)-1)]-cs[max(i-1,0)]; t/=np.linalg.norm(t); s=np.cross(UP,t); s=s/np.linalg.norm(s) if np.linalg.norm(s)>.05 else np.array([1.,0,0]); u=np.cross(t,s); rx,ry=rs[i] if np.ndim(rs[i]) else (rs[i],rs[i]); R.append(np.outer(np.cos(th),s)*rx+np.outer(np.sin(th),u)*ry)
    R=np.stack(R); P=R+cs[:,None]; nn=R/(np.linalg.norm(R,axis=-1,keepdims=True)+1e-9); C=lit(nn,amb)[...,None]*(np.asarray(col,float) if cols is None else np.asarray(cols,float)[:,None]); v=np.linspace(0,uvn[1],len(cs)); M.grid(mat,P,np.stack([np.tile(np.linspace(0,uvn[0],n+1),(len(cs),1)),np.tile(v[:,None],(1,n+1))],-1),np.clip(C,0,1),bn)
    if caps:
        for k in(0,-1): cc=cs[k]; T=np.stack([np.repeat(cc[None],n,0),P[k,:-1],P[k,1:]],1); M.tri(mat,T,0.,np.clip(C[k].mean(0),0,1),bn)
def ball(c,rx,ry,col,bn=0,n=8,k=5,amb=.6): a=np.linspace(-np.pi/2,np.pi/2,k+1); tube([np.asarray(c,float)+UP*ry*math.sin(x) for x in a],[max(rx*math.cos(x),1) for x in a],col,bn,n,amb=amb,caps=False)
def fr(p,q): t=p.tan(q); return p.P3(np.array(q),np.array(0.)),np.array([t[0],0,t[1]]),np.array([t[1],0,-t[0]])   # Ursprung, vor, links
def shadow(P,r,a=1.,lift=14): r=np.clip(np.broadcast_to(np.asarray(r,float),P.shape[:2]),0,1); M.grid('shadow',P+UP*lift,np.stack([.5+.477*r,np.full(r.shape,.5)],-1),np.array([.08,.09,.20])*a)
def blob(p,q,v,hq,hv,r0=0.,lift=14):
    t=np.linspace(0,2*np.pi,13); rr=np.array([0,.4,.75,1.]); Q=q+np.cos(t)[:,None]*rr*hq; V=v+np.sin(t)[:,None]*rr*hv; shadow(p.P3(Q,V),(r0+(1-r0)*rr)[None],lift=lift)
def noise1(t,sd): r=np.random.default_rng(sd); return sum(a*np.sin(k*t+r.uniform(0,6.28)) for k,a in((2,.06),(3,.05),(5,.035),(7,.02)))
ROADS=[(p,np.arange(0,p.L,350.)) for p in(H,B)]; RP=np.concatenate([p.P3(q,0*q) for p,q in ROADS]); RW=np.concatenate([(wH if p is H else wB)(q)[:,:2].max(1) for p,q in ROADS])
from scipy.spatial import cKDTree
_kd=cKDTree(RP[:,[0,2]])
def clear(P,gap=260.,name=''):
    """Punkte, die in eine Fahrbahn ragen wuerden, unter die Fahrbahn druecken"""
    P=np.array(P,float); f=P.reshape(-1,3); d,i=_kd.query(f[:,[0,2]],k=14); 
    lim=np.where(d<RW[i]+gap+230,RP[i][...,1]-520,1e9).min(1); m=f[:,1]>lim; f[m,1]=lim[m]; return f.reshape(P.shape)
GR=3300.
def guv(P): return P[...,[0,2]]/GR
def hill(cx,cy,a,b,rot,base,cl,Hh,sd=0,ck=True,n=26,mat='grass'):
    """Huegel mit Felskante: Halbachsen in px"""
    t=np.linspace(0,2*np.pi,n+1); r=1+noise1(t,sd); r[-1]=r[0]; c,s=math.cos(math.radians(rot)),math.sin(math.radians(rot)); X,Z=np.cos(t)*a*r,np.sin(t)*b*r; X,Z=cx+X*c-Z*s,cy+X*s+Z*c
    ring=lambda k,y:np.stack([(cx+(X-cx)*k-CX)*SCALE,np.broadcast_to(y,X.shape),(cy+(Z-cy)*k-CY)*SCALE],-1); C=np.stack([ring(1.05,base),ring(1.,base+cl)]); C=clear(C) if ck else C; per=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[1],axis=0),axis=1))]; per=per/per[-1]*max(1,round(per[-1]/4200))
    if cl>0: n_=gnorm(C); M.grid('cliff',C[::-1],np.stack([np.tile(per,(2,1)),np.tile([[0.],[1.]],(1,n+1))],-1),(lit(n_*np.sign((n_*(C-px(cx,cy))).sum(-1,keepdims=True)),.78)[...,None]*np.ones(3))[::-1])
    k=np.array([1,.82,.6,.34,0.02]); G=np.stack([ring(x,base+cl+Hh*(1-x**1.7)) for x in k]); G=clear(G) if ck else G; surf(mat,G,guv(G),amb=.55)
def low(cx,cy,a,b,rot,h,sd=0,n=26):
    t=np.linspace(0,2*np.pi,n+1); r=1+noise1(t,sd); r[-1]=r[0]; c,s=math.cos(math.radians(rot)),math.sin(math.radians(rot)); X,Z=np.cos(t)*a*r,np.sin(t)*b*r; X,Z=cx+X*c-Z*s,cy+X*s+Z*c
    G=np.stack([np.stack([(cx+(X-cx)*k-CX)*SCALE,np.full(n+1,y),(cy+(Z-cy)*k-CY)*SCALE],-1) for k,y in((0.02,h),(.5,h),(.86,h*.75),(1.,15),(1.1,-260))]); G=clear(G); M.grid('sand',G,G[...,[0,2]]/2600,np.array([1,1,.97,.88,.70])[:,None,None]*np.array([1,1,1.])*np.ones(G.shape))

# ================================================================ Meer
g=np.r_[-120000,-85000,np.linspace(-60000,60000,9),85000,120000]; G=np.stack(np.broadcast_arrays(g[:,None],0.,g[None]),-1); M.grid('water',G,G[...,[0,2]]/9000,np.clip(.93+.07*np.sin(G[...,:1]/17000+1)+.07*np.sin(G[...,2:]/13000),0,1)*np.array([.96,1.,1.]))
gk=np.linspace(-60000,60000,9); K.grid(FALL,np.stack(np.broadcast_arrays(gk[:,None],-700.,gk[None]),-1),up=UP)

# ================================================================ Huegelkette links von Einmuendung, Tunnel und Start
qa,qb=H.S(('h8',6)),H.L+H.S(('s1',-10)); qs=np.r_[np.arange(qa,H.S('m1'),1500),np.arange(H.S('m1'),H.L-12000,1250),np.linspace(H.L-12000,qb,14)]; n=len(qs); x=(qs-qa)/(qb-qa); win=ss(np.clip(np.minimum((qs-qa)/9000,(qb-qs)/9000),0,1))
OFF=[230,430,2400,5400,9500,15000,22000]; HT=[-90,950,2300,4300,6000,4300,-1900]; Al=wH(qs)[:,0]; y=H.y(qs); wob=np.stack([np.interp(qs,np.linspace(qa,qb,16),np.random.default_rng(i).uniform(.82,1.2,16)) for i in range(7)])
rows=[]
for i,(o,h) in enumerate(zip(OFF,HT)):
    k=win*(wob[i] if i>1 else 1); P=H.pt(qs,Al+o*(.45+.55*win if i>1 else 1)); yy=y*np.where(i==0,1,win**.6)+h*k-(1-win)*(200 if i>0 else 0); rows.append(np.stack([P[:,0],yy,P[:,1]],-1))
G=np.stack(rows); per=(qs-qs[0])/3600
M.grid('cliff',G[1::-1],np.stack([np.tile(per,(2,1)),np.tile([[0.],[1.]],(1,n))],-1),np.array([1.,.84])[:,None,None]*np.ones((2,n,3))); G2=G[1:].copy(); G2[1:]=clear(G2[1:],600); surf('grass',G2,guv(G2),amb=.52)
SK=dict(qs=qs,G=G,win=win)
def hillpt(q,o): j=np.argmin(np.abs(qs-q)); return np.array([np.interp(o,OFF,SK['G'][:,j,k]) for k in range(3)])

# Vulkan mit Rauch und Schriftzug am Hang
vc=px(2,92); t=np.linspace(0,2*np.pi,25); rr=1+noise1(t,4)*1.3; rr[-1]=rr[0]; pr=[(15500,1500),(11000,5200),(7600,9800),(5000,14200),(3300,17300),(2500,16300),(100,15200)]
G=np.stack([np.stack([vc[0]+np.cos(t)*r*rr,np.full(25,float(h)),vc[2]+np.sin(t)*r*rr],-1) for r,h in pr]); surf('volcano',G,np.stack([np.tile(np.linspace(0,9,25),(7,1)),np.tile(np.array([[1.9],[1.4],[.9],[.4],[0],[.15],[.3]]),(1,25))],-1),np.array([1,1,1,1,.95,.55,.45])[:,None,None]*np.ones(3),amb=.55)
for i,(dy,s) in enumerate(((1500,2600),(4300,3500),(7600,4600),(11200,5200))):
    c=vc+UP*(16600+dy)+np.array([700*i,0,-500*i]); 
    for a in(.4,1.97): d=np.array([math.cos(a),0,math.sin(a)])*s; M.quad('puff',[c-d+UP*s*.8,c+d+UP*s*.8,c+d-UP*s*.8,c-d-UP*s*.8],c=(1.,.86-.0*i,.80))
pc=hillpt(H.S(('t0',2)),9300); look=px(290,330)-pc; look[1]=0; look/=np.linalg.norm(look); rt=np.cross(look,UP); c=pc+look*1500+UP*1900; w,h=7800,1950; u=np.linspace(-1,1,9); top=np.stack([c-rt*w*a*-1*-1+UP*(h-900*a*a)-look*900*a*a for a in -u*1.]); 
top=np.stack([c+rt*w*a+UP*(h-700*a*a) for a in u]); M.grid('hill',np.stack([top,top-UP*2*h],1),np.stack([np.stack([(1-u)/2,0*u],-1),np.stack([(1-u)/2,0*u+1],-1)],1),1.)
for a in np.linspace(-.92,.92,10): p=c+rt*w*a-UP*(h*.75); box(p-UP*900,rt*45,UP*1000,look*45,(.75,.76,.8))

# ================================================================ Tunnel
T0,T1=TUN; q=np.linspace(T0,T1,25); w=wH(q); Y=H.y(q); LP=lambda v,h:(lambda p:np.stack([p[:,0],Y+h,p[:,1]],-1))(H.pt(q,np.broadcast_to(v,q.shape))); wl_,wr_=w[:,0],w[:,1]; f=np.round((T1-T0)/1700)*(q-T0)/(T1-T0)
M.grid('tarrow',np.stack([LP(wl_+60,1650.),LP(wl_-10,372.)],1),np.stack([np.stack([f,0*f],-1),np.stack([f,0*f+1],-1)],1),np.array([.85,1.])[None,:,None]*np.ones((25,2,3)))
hc=np.array([1650,2150,2420,2420,2150,1750.]); vv=np.stack([wl_+60,wl_*.72,wl_*.25,-wr_*.25,-wr_*.72,-wr_-60],1); C=np.stack([LP(vv[:,i],hc[i]) for i in range(6)],1); M.grid('tceil',C,np.stack([np.tile(np.linspace(-1.5,2.5,6),(25,1)),np.tile(((q-T0)/1500)[:,None],(1,6))],-1),np.array([1.1,.9,.8,.8,.95,1.25])[None,:,None].clip(0,1)*np.ones((25,6,3)))
# rechte Seite: Pfeiler, Sturz, haengendes Gras
VI=(.52,.48,.84); M.grid('plain',np.stack([LP(-wr_-60,1750.),LP(-wr_-330,1720.),LP(-wr_-330,2350.)],1),0.,np.array([.8,.95,1.])[None,:,None]*np.array(VI))
g_=(q-T0)/2600; M.grid('vines',np.stack([LP(-wr_-350,2420.),LP(-wr_-380,1420.)],1),np.stack([np.stack([g_,0*g_+.02],-1),np.stack([g_,0*g_+.98],-1)],1),1.)
for a in np.linspace(T0+300,T1-300,7):
    o,fw,l=fr(H,a); wr0=wH(np.array([a]))[0,1]; c=o-l*(wr0+240); y0=c[1]
    for s in(1,-1):
        for z,k in((190,.0),(-190,.0)): pass
    P=[]
    for hgt,e in((-60,1.55),(260,1.1),(900,1.),(1450,1.2),(1800,1.9)): P.append([c+UP*hgt+l*(150*sx)+fw*(260*e*sz) for sx,sz in((1,-1),(1,1),(-1,1),(-1,-1),(1,-1))])
    P=np.array(P); M.grid('plain',P,0.,np.array([(.62,.58,.92),(.98,.98,1.),(.62,.58,.92),(1,1,1),(.62,.58,.92)])[None]*np.ones((5,5,3))); K.tri(WALL,np.array([[P[0,0],P[3,1],P[0,1]],[P[0,0],P[3,0],P[3,1]]])) if 0 else None
# Grasdach bis in den Hang, Stirnseiten
jj=[np.argmin(np.abs(qs-x)) for x in q]; hz=np.stack([H.P3(q,wl_+2700)[:,0],np.array([SK['G'][2,j,1]+450 for j in jj]),H.P3(q,wl_+2700)[:,2]],-1); R=np.stack([LP(-wr_-360,2380.),LP(-wr_*.3,3000.),LP(wl_*.6,3450.),hz],1); surf('grass',R,guv(R),amb=.62)
for i,e in((0,-1),(-1,1)):
    o,fw,l=fr(H,q[i]); a,b=wl_[i],wr_[i]; y0=Y[i]; pt=lambda v,h:np.array([*H.pt(q[i],v)[:1],y0+h,H.pt(q[i],v)[1]])+fw*e*60
    inn=[pt(a+20,-60),pt(a+60,1650),pt(a*.72,2150),pt(0,2430),pt(-b*.72,2150),pt(-b-60,1750),pt(-b-330,1720)]; out=[pt(a+1500,-60),pt(a+1700,1700),hz[i]+fw*e*60,R[i,2]+fw*e*60,R[i,1]+fw*e*60,pt(-b-355,2400),pt(-b-365,2300)]
    ex=np.array([1.,1,1,1,1,1,1]); M.grid('grass',np.stack([np.array(inn),np.array(out)],1),np.stack([guv(np.array(inn))+np.array(inn)[:,1:2]/GR,guv(np.array(out))+np.array(out)[:,1:2]/GR],1),np.array([.80,1.])[None,:,None]*np.ones((7,2,3)))
    tube(np.array(inn[1:6])+fw*e*30,[110]*5,(.95,.95,1.),n=6); tube([inn[0]+fw*e*30,inn[1]+fw*e*30],[150,120],(.95,.95,1.),n=6); tube([inn[5]*np.array([1,0,1])+UP*(y0-60)+fw*e*30,inn[5]+fw*e*30],[150,120],(.95,.95,1.),n=6)
    vq=np.array(inn[1:6]); vq=vq+fw*e*70; k=np.linspace(0,2.5,5); M.grid('vines',np.stack([vq+UP*230,vq-UP*520],1),np.stack([np.stack([k,0*k+.02],-1),np.stack([k,0*k+.98],-1)],1),1.)
o,fw,l=fr(H,T0-250); a=np.linspace(-1,1,13); aw,bw=wl_[0]+350,wr_[0]+350; mid=(aw-bw)/2; hw=(aw+bw)/2; tp=np.stack([o+l*(mid-hw*1.06*x)+UP*(3320-1500*x*x) for x in a]); bt=np.stack([o+l*(mid-hw*.98*x)+UP*(2580-1500*x*x) for x in a]); M.grid('tunnel',np.stack([tp,bt],1),np.stack([np.stack([(a+1)/2,0*a+.02],-1),np.stack([(a+1)/2,0*a+.98],-1)],1),1.)

# Grashuegel im Tunnelbogen, Felsfuss zur Lagune
q1=np.linspace(H.S(('m1',-7)),H.S(('t4',1)),30); e1=H.P3(q1,-wH(q1)[:,1]-250,-40.); cl=np.stack([e1[-1]*(1-k)+e1[0]*k for k in np.linspace(0,1,9)[1:-1]]); mid_=(e1[0]+e1[-1])/2; inn=e1.mean(0); od=mid_-inn; od[1]=0; od/=np.linalg.norm(od); cl+=od*np.sin(np.linspace(0,np.pi,9)[1:-1])[:,None]*1700; ring=np.concatenate([e1,cl,e1[:1]]); cc=ring[:-1].mean(0)
G=np.stack([ring*k+cc*(1-k)+UP*(520*(1-k**2)) for k in(1,.8,.5,.02)]); surf('grass',G,guv(G),amb=.66)
rgf=np.random.default_rng(9)
for i in range(46):
    r_=ring[rgf.integers(len(ring)-1)]; k=rgf.uniform(.35,.93); p=r_*k+cc*(1-k)+UP*(520*(1-k*k)+70); s=85; col=[(.95,.2,.2),(1,.88,.2),(1,1,1)][i%3]; a=rgf.uniform(0,3); d=np.array([math.cos(a),0,math.sin(a)])*s; e=np.array([-math.sin(a),0,math.cos(a)])*s; M.quad('plain',[p-d+UP*40,p+e+UP*40,p+d+UP*40,p-e+UP*40],c=col)
UU=[s for s in SECT if s['name']=='U'][0]; q2=np.linspace(H.S(('t4',1)),H.L+H.S(('s1',-14)),14)[1:]
i0=int(len(UU['q'])*.32); ed=lambda P,D,o:P+(P-D)/np.linalg.norm(P-D,axis=1)[:,None]*o; Dr=ed(UU['D'],UU['A'],150.)[i0:-6]; Al_=ed(UU['A'],UU['D'],2500.)[i0]; e2=H.P3(q2,-wH(q2)[:,1]-150)
poly=np.concatenate([[Al_,UU['A'][i0]*.5+UU['D'][i0]*.5],Dr,cl[::-1]*0+cl[::-1],e2,[H.P3(q2[-1:],wH(q2[-1:])[:,0]+2500)[0]]]) if 0 else np.concatenate([[Al_,(UU['A'][i0]+UU['D'][i0])/2],Dr,e1[:1],cl[::-1],e1[-1:],e2,[H.P3(q2[-1:],wH(q2[-1:])[:,0]+2500)[0]]])
tp=poly.copy(); nd=len(Dr)+2; dk=np.zeros(len(poly)); dk[:nd]=450; dk[nd+9:]=450; tp[:,1]-=dk; ou=np.gradient(tp,axis=0); ou=np.stack([-ou[:,2],0*ou[:,0],ou[:,0]],-1); ou/=np.linalg.norm(ou,axis=1)[:,None]+1e-9; ct=px(190,250); ou*=np.sign((ou*(ct-tp)).sum(1))[:,None]; bt=tp+ou*420; bt[:,1]=-150; bt=np.where((np.abs(bt-tp)[:,[0]]<1e9),bt,bt); per=np.r_[0,np.cumsum(np.linalg.norm(np.diff(tp,axis=0),axis=1))]/3600
M.grid('cliff',np.stack([tp,bt],1),np.stack([np.stack([per,0*per],-1),np.stack([per,0*per+1],-1)],1),np.array([1.,.85])[None,:,None]*np.ones((len(tp),2,3)))

# ================================================================ Inseln, Straende, Huegel
low(196,262,40,17,28,240,1); low(330,232,34,17,30,260,2); low(255,440,118,34,14,430,3,34); low(150,385,26,52,0,430,4); low(392,398,50,28,-27,500,5); low(420,440,52,20,-27,700,6); low(320,310,18,8,20,160,8)
hill(388,398,34,17,-27,350,900,3000,11); hill(235,536,88,30,12,150,1500,5200,12); hill(112,392,26,46,8,150,1300,4300,13); hill(330,535,46,24,-14,150,1100,3300,14); hill(132,316,16,18,0,150,900,2600,15)
hill(620,250,40,24,20,-200,900,3600,16,False,16); hill(560,150,30,16,-10,-200,700,2600,17,False,16); hill(200,30,46,20,0,-200,900,4200,18,False,16)
# Boeschungen beiderseits der Holzbruecke
def bank(p,q0,q1,side,wf,rows,n=16):
    q=np.linspace(q0,q1,n); w=ss(np.minimum((q-q0),(q1-q))/1800); e=wf(q)[:,0 if side>0 else 1]; P=[]
    for o,h in rows: P.append(p.P3(q,side*(e+o))+UP*0+np.outer((h if o>200 else h*1.)*(np.ones(n) if h<0 else .25+.75*w),UP))
    P=np.stack(P); per=(q-q0)/3300; M.grid('cliff',P[1::-1],np.stack([np.tile(per,(2,1)),np.tile([[0.],[1.]],(1,n))],-1),np.array([1.,.85])[:,None,None]*np.ones((2,n,3))); surf('grass',P[1:],guv(P[1:]),amb=.6); return q,w,e
wq0,wq1=B.S(('w0',1)),B.S(('d0',-5))
for sd,rw in((1,((160,-420),(330,620),(1500,760),(3600,420),(4600,-1500))),(-1,((160,-420),(330,620),(1500,760),(3300,700)))):
    q,w,e=bank(B,wq0,wq1,sd,wB,rw); L_=wq1-wq0; u=np.round(L_/5200)*(q-wq0)/L_
    for o,h,k,c0 in((900,3500,0.,1.),(2000,4600,.37,.80)): P=B.P3(q,sd*(e+o)); M.grid('jungle',np.stack([P+UP*(560+h*(.7+.3*w))[:,None],P+UP*420],1),np.stack([np.stack([u+k,0*u+.03],-1),np.stack([u+k,0*u+.97],-1)],1),np.array([1.,.72])[None,:,None]*c0*np.ones((len(q),2,3)))

# ================================================================ Pfeiler unter hohen Fahrbahnen
def pillar(p,q):
    o,f,l=fr(p,q); y=o[1]; 
    if y<700: return
    d,i=_kd.query(o[[0,2]],k=60); 
    if ((np.abs(RP[i][:,1]-y)>900)&(d<RW[i]+1500)).any(): return
    ww=(wH if p is H else wB)(np.array([q]))[0]; hw=min(1500,(ww[0]+ww[1])*.27); c=o+l*(ww[0]-ww[1])/2; yb=y-600
    T=np.linspace(0,np.pi,9); arc=np.stack([c+l*(hw*1.25*math.cos(a))+UP*(yb-y-math.sin(a)*1100) for a in T]); 
    for s in(1,-1): A=arc+f*s*520; cen=c+f*s*520+UP*(yb-y); M.tri('plain',np.stack([np.repeat(cen[None],8,0),A[:-1],A[1:]],1),0.,(.98,.66,.14) if s>0 else (.94,.60,.12))
    M.grid('plain',np.stack([arc+f*520,arc-f*520],1),0.,np.linspace(1,.7,9)[:,None,None]*np.array([.98,.62,.12]))
    for s in(1,-1): r=560; z=c+f*s*560+UP*(yb-y-470); M.quad('drum',[z-l*r*s+UP*r*.9,z+l*r*s+UP*r*.9,z+l*r*s-UP*r*.9,z-l*r*s-UP*r*.9])
    b=c+UP*(yb-y-900); h=(b[1]+200)/2; 
    if h>50: box(b-UP*h,l*620,UP*h,f*430,(.96,.92,.80)); z=min(420,h); box(np.array([b[0],-60+z,b[2]]),l*760,UP*z,f*560,(.86,.66,.36))
for q in np.arange(H.S(('s1',4)),H.S('f0'),7600): pillar(H,q)
for q in np.arange(H.S('f1'),H.S('h9'),7600): pillar(H,q)
for q in list(np.arange(B.S('b1'),B.S(('b8',4)),7300))+[B.S('u1'),B.S(('u2',2))]: pillar(B,q)

# ================================================================ Startbogen, Ziellinie, Wimpel, Ballons
import json
o,f,l=fr(H,0.); ws=wH(np.array([0.]))[0]; vm=(ws[0]-ws[1])/2; r0,leg=[float(x) for x in open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','textures','arch.txt')).read().split()]
ri=(ws[0]+ws[1])/2+430; R=ri/r0; c=o+l*vm-UP*80; a=np.linspace(math.pi,0,33); ar=lambda r,d:np.stack([c+l*(-r*math.cos(x))*-1*-1+UP*r*math.sin(x)+f*d for x in a])
u=np.linspace(0,1,33); uv=np.stack([np.stack([u,0*u+.02],-1),np.stack([u,0*u+.98],-1)],1); F=-f   # Vorderseite zeigt zu den ankommenden Fahrern
side=lambda r,d:np.stack([c+l*(-r*math.cos(x))+UP*r*math.sin(x)+f*d for x in a[::-1]])   # links nach rechts aus Fahrersicht
lf=lambda r,d:np.stack([c-l*(r*math.cos(x))+UP*r*math.sin(x)+f*d for x in a])
M.grid('arch',np.stack([lf(R,-420),lf(ri,-420)],1),uv,1.); M.grid('arch',np.stack([lf(R,420),lf(ri,420)],1),np.stack([1-uv[...,0],uv[...,1]],-1),.86)
for r,k in((ri,.80),(R,1.)): M.grid('plain',np.stack([lf(r,-420),lf(r,-150),lf(r,-150),lf(r,150),lf(r,150),lf(r,420)],1),0.,np.array([(.95,.93,.92),(.95,.93,.92),(.84,.14,.16),(.84,.14,.16),(.95,.93,.92),(.95,.93,.92)])[None]*k*np.ones((33,6,3)))
for r,d in((ri,-430),(R,-430),(ri,430),(R,430)): tube(lf(r,d)[::2],[135]*17,(.62,.72,.84),n=6,amb=.5)
for s in(1,-1):
    for rx in((ri+R)/2,): box(c+l*s*rx+UP*150,l*(R-ri)*.62,UP*330,f*620,(.22,.28,.86))
for x in(-.62,-.2,.2,.62): p=lambda rr:c+l*rr*math.sin(x)+UP*rr*math.cos(x)-f*440; tube([p(R-170),p(R+260)],[150,120],(.80,.86,.90),n=6)
v=np.linspace(ws[0]-20,-ws[1]+20,3); G=H.P3(np.array([[-190.]*3,[190.]*3])+0.,np.stack([v,v]),6.); M.grid('check',G,np.stack([np.array([[0,7.,14.]]*2),np.array([[0]*3,[1.]*3])],-1),1.)
shadow(H.P3(np.array([-700.,-260,200,640])[:,None]*np.ones(5),np.tile(np.linspace(ws[0],-ws[1],5),(4,1))),np.array([1,.45,.45,1.])[:,None]*np.ones((4,5)))
FC=[(.94,.20,.24),(.98,.86,.20),(.86,.58,.90),(.30,.44,.80),(.97,.97,.97),(.98,.62,.14)]
def pennants(a,b,n=14,sag=520,w=250,h=430,k0=0):
    a,b=np.asarray(a),np.asarray(b); t=np.linspace(0,1,n*2+1); C=a[None]*(1-t[:,None])+b[None]*t[:,None]-UP*(4*sag*t*(1-t))[:,None]; d=(b-a)/np.linalg.norm(b-a); M.grid('plain',np.stack([C+UP*22,C-UP*22],1),0.,(.80,.62,.36))
    for i in range(n): p=C[2*i+1]; col=np.array(FC[(i+k0)%6]); M.tri('plain',[p-d*w,p+d*w,p-UP*h],0.,np.stack([col*1.,col*.95,col*.8]))
def pole(p,h,col=(.92,.92,.94),r=70): tube([p-UP*100,p+UP*h],[r,r*.8],col,n=5)
for i,q in enumerate((-14500,2600,6400,10500,14200)):
    x=q%H.L; oo,ff,ll=fr(H,x); w=wH(np.array([x]))[0]; A_=oo+ll*(w[0]+330); D_=oo-ll*(w[1]+330)+ff*(900 if i%2 else -900); pole(A_,2500); pole(D_,2500); pennants(A_+UP*2450,D_+UP*2450,k0=i)
BC=[(.55,.88,.16),(.92,.13,.16),(1.,.80,.10),(.50,.14,.80),(.12,.66,.82),(.98,.45,.10),(.90,.16,.52)]
for i,s in enumerate((1,-1)):
    p=c+l*s*(R+500)+UP*1500; b=bone(f'Balloon{i}',p); r_=np.random.default_rng(20+i)
    for j in range(8):
        z=np.array([r_.uniform(-1000,1000),r_.uniform(500,3000),r_.uniform(-800,800)]); ball(z,470,560,BC[(j+i)%7],b,7,5,amb=.55); M.tri('plain',[z-UP*540-[12,0,0],z-UP*540+[12,0,0],np.array([0,-1200.,0])],0.,(.97,.97,.97),b)
    ks=[(k,p[1]+170*math.sin(2*math.pi*(k/NF*3+i*.4))) for k in np.linspace(0,NF,37)]; ANIM[f'Balloon{i}']=dict(r=(0,0,[(k,5*math.sin(2*math.pi*(k/NF*2+i*.3))) for k in np.linspace(0,NF,25)]),t=(p[0],ks,p[2]))

# ================================================================ Werbetafeln, Schilder
def bill(p,q,v,tex,w=1500,h=750,y=560,turn=0.,back=(.80,.82,.86)):
    """Tafel neben der Strecke; zeigt den Fahrern entgegen, turn = Drehung zur Strecke (0..1)"""
    o,f,l=fr(p,q); s=1 if v>0 else -1; n=-f*(1-turn)-l*s*turn; n/=np.linalg.norm(n); r=np.cross(UP,n); c=o+l*v+UP*(y+h); q_=[c-r*w+UP*h,c+r*w+UP*h,c+r*w-UP*h,c-r*w-UP*h]
    M.quad(tex,q_); b=[x-n*110 for x in q_]; M.quad('plain',b,c=back); q_=np.array(q_); b=np.array(b); M.grid('plain',np.stack([np.r_[q_,q_[:1]],np.r_[b,b[:1]]],1),0.,(.92,.92,.95))
    for k in(-.6,.6): e=c+r*w*k-n*60; box(e-UP*(h+y/2+260),r*55,UP*(y/2+280),n*55,(.80,.82,.86))
e=lambda p,q,side:float((wH if p is H else wB)(np.array([p.m(q)]))[0][0 if side>0 else 1])
def billH(r,side,t,o=900,**k): q=H.m(H.S(r)); bill(H,q,side*(e(H,q,side)+o),t,**k)
def billB(r,side,t,o=900,**k): q=B.S(r); bill(B,q,side*(e(B,q,side)+o),t,**k)
for r,t in((('start',-44),'s_wario'),(('start',-35),'s_peach'),(('start',-25),'s_mario'),(('start',-14.5),'s_toad')): billH(r,1,t,o=800,turn=.62,w=1650,h=820)
for r,t in((('t4',0),'s_yoshi'),(('t4',9),'s_ghost'),(('t4',18),'s_pac'),(('t4',27),'s_mario'),(('t4',36),'s_wario')): billH(r,-1,t,o=750,turn=.45)
for r,t in((('h1',5),'s_toad'),(('h2',3),'s_peach'),(('h2',12),'s_mario'),(('h3',1),'s_pac'),(('h3',11),'s_wario'),(('h4',4),'s_yoshi')): billH(r,1,t,o=800,turn=.7)
for r,sd,t in((('d0',7),-1,'s_toad'),(('d1',2),-1,'s_peach'),(('d0',16),1,'s_pac'),(('d1',4),1,'s_yoshi'),(('d2',4),1,'s_mario'),(('g1',2),1,'s_ghost')): billB(r,sd,t,o=1000,turn=.4)
# Anzeigetafel an der Trennspitze
tip=Uf[5]; din=H.tan(H.S(('f0',10))); fw=np.array([din[0],0,din[1]]); rt=np.cross(fw,UP); c=tip+fw*900+UP*2350; w,h=1750,875; q_=[c-rt*w+UP*h,c+rt*w+UP*h,c+rt*w-UP*h,c-rt*w-UP*h]; M.quad('board',q_); M.quad('plain',[x+fw*130 for x in q_],c=(.2,.22,.4)); b_=np.array(q_)+fw*130; q_=np.array(q_); M.grid('plain',np.stack([np.r_[q_,q_[:1]],np.r_[b_,b_[:1]]],1),0.,(.9,.9,.94)); box(c+fw*70-UP*(h+1100),rt*110,UP*1300,fw*70,(.55,.60,.68))
box(c+UP*(h+190)+fw*60,rt*620,UP*190,fw*70,(.12,.12,.16)); [ball(c+UP*(h+190)+rt*x-fw*20,120,120,(1.,.98,.75),n=6,k=4,amb=.9) for x in(-380,0,380)]
def arrow(p,q,v,y=700,w=900,h=450):
    o,f,l=fr(p,q); c=o+l*v+UP*(y+h); r=-(l*.35)+f*.94; r/=np.linalg.norm(r); n=np.cross(r,UP); r=np.cross(UP,-n)*1.; M.quad('arrow',[c-r*w+UP*h,c+r*w+UP*h,c+r*w-UP*h,c-r*w-UP*h],((1,0),(0,0),(0,1),(1,1))); box(c-UP*(h+y/2+100)+n*40,r*60,UP*(y/2+150),n*40,(.7,.74,.8))
for r in(('b5',9),('b6',2),('b6',11)): q=B.S(r); arrow(B,q,e(B,q,1)+520)
# Tor MARIO KART am Strandende
q=B.S(('g',1)); o,f,l=fr(B,q); a_,b_=e(B,q,1)+320,e(B,q,-1)+320
for s,w in((1,a_),(-1,b_)): box(o+l*s*w+UP*1150,l*210,UP*1400,f*210,(.72,.40,.14)); box(o+l*s*w+UP*2600,l*270,UP*90,f*270,(.86,.54,.22))
u=np.linspace(.185,.815,9); x=np.linspace(a_-150,-b_+150,9); tp=np.stack([o+l*z+UP*2520 for z in x]); 
for s,uu in((-1,u),(1,u[::-1])): M.grid('arch',np.stack([tp+f*s*70,tp-UP*900+f*s*70],1),np.stack([np.stack([uu,0*uu+.04],-1),np.stack([uu,0*uu+.80],-1)],1),1.)

# ================================================================ Strandlampen, Palmen, Totems
def lamp(p,q,v,h=2700):
    o,f,l=fr(p,q); b=o+l*v; s=-1 if v>0 else 1; tube([b-UP*250,b+UP*350,b+UP*420,b+UP*h],[135,125,95,75],n=6,cols=[(.96,.50,.62),(.98,.70,.70),(.96,.78,.50),(.97,.95,.90)],caps=False); t=b+UP*h; ball(t+UP*60,190,170,(.97,.90,.86),n=6,k=4)
    for d in(l,-l):
        pr=t+UP*120
        for i,(x,y,wd,c) in enumerate(((620,430,260,(.98,.52,.72)),(1250,480,300,(.96,.36,.62)),(1800,330,280,(.98,.55,.70)),(2250,60,190,(.98,.62,.34)))): z=t+d*x+UP*y; M.quad('plain',[pr-f*wd*.6,pr+f*wd*.6,z+f*wd,z-f*wd],c=[c,c,tuple(min(1,k*1.12) for k in c),tuple(min(1,k*1.12) for k in c)]); pr=z
for p,L_ in((H,[(('t5',2),-1),(('start',13),1),(('s2',2),-1),(('h2',7),-1),(('h4',14),1),(('h6',4),-1),(('h8',4),1),(('m0',9),1)]),(B,[(('b2',6),-1),(('b3',0),1),(('b4',14),-1),(('b7',4),1),(('d0',12),-1),(('d2',12),1),(('g1',12),-1),(('u0',-4),-1),(('u2',4),-1),(('u3',8),-1)])):
    for r,s in L_: q=p.m(p.S(r)); lamp(p,q,s*(e(p,q,s)+470))
def palm(b,h=2300,s=1250,lean=(0,0),col=1.):
    b=np.asarray(b,float); tp=b+np.array([lean[0],h,lean[1]]); tube([b-UP*150,b+(tp-b)*np.array([.25,.5,.25]),tp],[130,95,75],(.62,.40,.20),n=5,caps=False)
    for a in(.3,1.87): d=np.array([math.cos(a),0,math.sin(a)])*s; c=tp+UP*s*.12; M.quad('palm',[c-d+UP*s*.95,c+d+UP*s*.95,c+d-UP*s*1.05,c-d-UP*s*1.05],c=(col,)*3)
r_=np.random.default_rng(31)
for x,y,h0 in((186,258,240),(205,266,240),(224,274,200),(172,250,240),(322,228,260),(262,424,430),(238,411,430),(300,450,430),(322,446,430),(150,352,430),(146,372,430),(210,462,420),(236,486,400),(268,502,400),(332,505,400),(405,378,2100),(372,396,2600),(398,404,2500),(120,300,2100),(142,322,2000)):
    p=clear(px(x,y,h0)[None])[0]
    if p[1]>=h0-1: palm(p,r_.uniform(1900,2700),r_.uniform(1200,1600),r_.uniform(-450,450,2))
for q,s in((qs[4],3300),(qs[9],5200),(qs[14],7500),(qs[24],6500),(qs[-12],4200),(qs[-7],3000)): palm(hillpt(q,s)-UP*80,2400,1500)
for r,s in((('w0',4),1),(('w0',7),-1),(('w0',14),1),(('w0',18),-1),(('w0',25),1),(('w0',29),-1),(('w0',35),1),(('w0',38),-1)): q=B.S(r); palm(B.P3(np.array(q),np.array(s*(e(B,q,s)+720)))+UP*450,2300,1500,tuple(-B.P3(np.array(q),np.array(float(s)))[[0,2]]*0+np.array([H.tan(0.)[0]*0,0])))
def totem(b,f):
    b=np.asarray(b,float); l=np.cross(UP,f); w=270; h=2900; C=[b-f*w+l*w,b-f*w-l*w,b+f*w-l*w,b+f*w+l*w,b-f*w+l*w]
    for i in range(4): M.quad('totem',[C[i]+UP*h,C[i+1]+UP*h,C[i+1]-UP*200,C[i]-UP*200],c=(1,1,1) if i==0 else (.82,)*3)
    M.quad('plain',[x+UP*h for x in C[:4]],c=(.98,.80,.2))
    for s in(1,-1): z=b+UP*2150-f*60; M.quad('plain',[z+l*s*w+UP*60,z+l*s*(w+800)+UP*620,z+l*s*(w+700)-UP*20,z+l*s*w-UP*420],c=[(.96,.36,.14),(1.,.72,.20),(.94,.30,.12),(.80,.12,.10)])
for r in(('w0',-1.5),('d0',-4)):
    q=B.S(r); o,f,l=fr(B,q)
    for s in(1,-1): totem(o+l*s*(e(B,q,s)+620),f)
# ================================================================ Strandhuetten, Schirme, Leuchtturm, Schiffe, Luftschiff
def hut(x,y,s=1.,yaw=0.,h0=420):
    c=px(x,y,h0); a=np.array([math.cos(yaw),0,math.sin(yaw)]); b=np.array([-a[2],0,a[0]]); box(c+UP*500*s,a*1500*s,UP*60*s,b*1100*s,(.90,.66,.32)); [box(c+a*i*1300*s+b*j*950*s+UP*700*s,a*60*s,UP*900*s,b*60*s,(.72,.46,.20)) for i in(1,-1) for j in(1,-1)]; box(c+UP*900*s,a*1150*s,UP*340*s,b*800*s,(.98,.86,.58))
    t=np.linspace(0,2*np.pi,11)
    for r0,r1,y0,y1 in((2100,1000,1450,2150),(1250,60,2100,2900)): P=np.stack([np.stack([c+a*r*s*1.15*math.cos(k)+b*r*s*math.sin(k)+UP*yy*s for k in t]) for r,yy in((r1,y1),(r0,y0))]); surf('thatch',P,np.stack([np.tile(np.linspace(0,8,11),(2,1)),np.array([[0]*11,[2.]*11])],-1),(1,.86,.72),amb=.6)
    M.quad('s_toad',[c+b*j_*830*s+a*k_*900*s*(1)+UP*yy*s for j_,k_,yy in((-1,1,1230),(-1,-1,1230),(-1,-1,620),(-1,1,620))])
hut(258,496,1.35,.3); hut(300,505,1.1,.0); hut(212,470,1.25,.65); hut(180,440,1.,.8); hut(150,412,.9,1.2)
for i,(x,y) in enumerate(((240,432),(256,444),(286,453),(306,455),(226,420),(192,268),(212,278))):
    b=clear(px(x,y,430 if y>300 else 240)[None])[0]; box(b+UP*600,[28,0,0],UP*640,[0,0,28],(.95,.95,.95)); t=np.linspace(0,2*np.pi,9); P=np.stack([b+np.array([math.cos(k)*750,1050,math.sin(k)*750]) for k in t]); T=np.stack([np.repeat((b+UP*1400)[None],8,0),P[:-1],P[1:]],1); M.tri('plain',T,0.,np.where((np.arange(8)%2)[:,None,None],np.array(BC[i%7]),1.)*np.ones((8,3,3)))
b=px(349,241,150); tube([b-UP*400,b+UP*350],[1900,1800],(.86,.82,.74),n=12); tube([b+UP*300,b+UP*900,b+UP*950,b+UP*4200],[720,680,520,400],n=10,cols=[(.72,.74,.76),(.82,.84,.86),(.45,.85,.80),(.97,.96,.93)]); tube([b+UP*4200,b+UP*4350,b+UP*4900],[600,600,360],n=10,cols=[(.95,.95,.92)]*2+[(1.,.95,.6)]); ball(b+UP*5300,420,420,(1.,.88,.12),n=8)
def ship(c,yaw,s=1.):
    c=np.asarray(c,float); a=np.array([math.cos(yaw),0,math.sin(yaw)])*s; b=np.array([-math.sin(yaw),0,math.cos(yaw)])*s; X=np.array([-6200,-5600,0,4200,7200.]); W_=np.array([900,1300,1500,1250,40.])
    for y0,y1,c0,k0,k1 in((-300,350,(.86,.12,.16),.8,.9),(350,1500,(.97,.97,.98),.9,1.06)):
        for sg in(1,-1): M.grid('plain',np.stack([np.stack([c+a*x*(1.03 if y>400 else 1)+b*sg*w*k+UP*y*s for x,w in zip(X,W_)]) for y,k in((y1,k1),(y0,k0))]),0.,np.array(c0)*(1. if sg>0 else .82))
    M.grid('plain',np.stack([np.stack([c+a*x*1.03+b*sg*w*1.06+UP*1480*s for x,w in zip(X,W_)]) for sg in(1,-1)]),0.,(.88,.80,.62))
    for x,y,hx,hy,hz,co in((-900,1950,4300,460,1050,(.97,.97,.99)),(-1300,2750,3300,360,850,(.94,.95,.98)),(-1500,3350,2300,260,650,(.97,.97,.99)),(-2300,4000,520,460,380,(.90,.20,.20)),(300,2000,3000,90,1075,(.35,.50,.72)),(-1300,2800,3200,80,870,(.35,.50,.72))): box(c+a*x+UP*y*s,a*hx,UP*hy*s,b*hz,co)
ship(px(545,540),.5,1.35)
c=px(560,415); a=np.array([.75,.12,.66]); b=np.array([-.66,0,.75]); P=np.stack([np.stack([c+a*x+b*sg*w+UP*y for x,w,y in((-3600,250,1500),(-2600,900,700),(0,1150,350),(2600,850,800),(3800,200,2100))]) for sg in(1,-1)]); K_=np.stack([c+a*x-UP*500 for x in(-3000,-2400,0,2400,3100)])
for sg in(0,1): M.grid('plain',np.stack([P[sg],K_]),0.,(np.array([1.,.7])[:,None,None]*np.array([.88,.48,.14]))*(1. if sg else .8))
for x,y,s in((540,398,900),(575,440,1100),(530,430,600)): p=px(x,y,-200); tube([p,p+UP*s*1.3,p+UP*s*2.1],[s,s*.75,s*.15],(.92,.50,.16),n=6)
palm(c-UP*0+a*200+UP*300,2600,1500)
# Luftschiff (kreist)
bc=px(270,300,14500); b=bone('Blimp',bc); tube([(0,0,z) for z in(-3300,-2700,-1300,400,2100,3000,3400)],[60,700,1300,1500,1150,520,40],n=10,bn=b,cols=[(.9,.15,.15),(.9,.15,.15),(.97,.97,.97),(.97,.97,.97),(.97,.97,.97),(.9,.15,.15),(.9,.15,.15)]); box((0,-1650,300),(330,0,0),(0,240,0),(0,0,850),(.3,.42,.85),bn=b)
for d in((0,1,0),(0,-1,0),(1,0,0),(-1,0,0)): d=np.array(d,float); M.quad('plain',[d*500+[0,0,-1900],d*1700+[0,0,-2700],d*1700+[0,0,-3500],d*300+[0,0,-3100]],c=(.95,.78,.15),bone=b)
k=np.linspace(0,NF,33); an=2*np.pi*k/NF; ANIM['Blimp']=dict(r=(0,[(x,-math.degrees(y)) for x,y in zip(k,an)],0),t=([(x,bc[0]+15000*math.cos(y)) for x,y in zip(k,an)],[(x,bc[1]+500*math.sin(2*y)) for x,y in zip(k,an)],[(x,bc[2]+12000*math.sin(y)) for x,y in zip(k,an)]))
# Schatten der Highway-Bruecke auf dem Beach-Weg, Palmenschatten
xq=B.S('x'); G=B.P3(np.linspace(xq-4300,xq+3700,9)[:,None]*np.ones(5),np.tile(np.linspace(2600,-2600,5),(9,1))); shadow(G,np.array([1,.55,.3,.25,.25,.25,.3,.55,1.])[:,None]*np.ones((9,5)))
for r,v,a_,b_ in((('d0',9),1700,1300,1000),(('d1',-3),-1500,900,1500),(('d1',12),600,1500,900),(('d2',8),-1700,1100,1200),(('w0',10),900,1500,800),(('w0',22),-900,1700,900),(('w1',2),700,1300,900)): blob(B,B.S(r),v,a_,b_,.35)

# ================================================================ Boostfelder (nur auf dem laengeren Beach-Weg)
def strip(q,v,hw=560,ln=1300):
    s=np.linspace(q,q+ln,3); P=np.stack([B.P3(s,np.full(3,v+hw),13.),B.P3(s,np.full(3,v-hw),13.)],1); r=(s-q)/ln; M.grid('zipper',P,np.stack([np.stack([0*r,1-r],-1),np.stack([0*r+1,1-r],-1)],1),1.); K.grid(ZIP,P,up=UP)
ZIPS=[(('b1',10),0),(('b2',10),-900),(('b4',2),900),(('w0',-13),0),(('w1',-2),-800),(('d0',5),800),(('d3',-10),0),(('g1',2),-900),(('g3',2),900)]
for r,v in ZIPS: strip(B.S(r),v)
