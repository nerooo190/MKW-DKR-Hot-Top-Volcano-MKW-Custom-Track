#!/usr/bin/env python3
"""Prueft die fertige SZS (KCL + KMP) auf Spielbarkeit. Aufruf: validate.py <arc-ordner> <wiimms-bin> <tmp>"""
import sys, struct, subprocess, re
import numpy as np
ARC,BIN,TMP=sys.argv[1:4]; bad=0
def fail(*a):
    global bad; bad+=1; print('FEHLER',*a)
subprocess.run([f'{BIN}/wkclt','DECODE',f'{ARC}/course.kcl','-d',f'{TMP}/chk.obj','-o'],capture_output=True)
V=[];T=[];F=[];fl=0
for l in open(f'{TMP}/chk.obj'):
    if l.startswith('v '): V.append([float(x) for x in l.split()[1:4]])
    elif l.startswith('g '): fl=int((re.search(r'_F([0-9A-Fa-f]{4})',l) or [0,'001E'])[1],16)
    elif l.startswith('f '): T.append([int(x.split('/')[0])-1 for x in l.split()[1:4]]);F.append(fl)
V=np.array(V);P=V[np.array(T)];F=np.array(F)&31; N=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]);N/=np.linalg.norm(N,axis=1)[:,None]
fi=np.where(N[:,1]>.3)[0]; A=P[fi][:,:,[0,2]]; e1,e2=A[:,1]-A[:,0],A[:,2]-A[:,0]; D=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]
def ground(p,up=250):
    """hoechste Flaeche unter p+up -> (Hoehe, Typ)"""
    q=np.array([p[0],p[2]])-A[:,0]; u=(q[:,0]*e2[:,1]-q[:,1]*e2[:,0])/D; v=(e1[:,0]*q[:,1]-e1[:,1]*q[:,0])/D; k=np.where((u>=-1e-4)&(v>=-1e-4)&(u+v<=1.0001))[0]
    if not len(k): return None
    y=P[fi[k],0,1]+u[k]*(P[fi[k],1,1]-P[fi[k],0,1])+v[k]*(P[fi[k],2,1]-P[fi[k],0,1]); ok=y<=p[1]+up
    if not ok.any(): return None
    j=np.where(ok)[0][np.argmax(y[ok])]; return y[j],F[fi[k[j]]]
wi=np.where(F==12)[0]; WP,WN=P[wi],N[wi]
def ray(o,d,maxd):
    """naechste Wand: (Abstand, Vorderseite?)"""
    h=np.cross(d,WP[:,2]-WP[:,0]); a=((WP[:,1]-WP[:,0])*h).sum(1); a=np.where(np.abs(a)<1e-9,1e-9,a); s=o-WP[:,0]; u=(s*h).sum(1)/a; q=np.cross(s,WP[:,1]-WP[:,0]); v=(q@d)/a; t=((WP[:,2]-WP[:,0])*q).sum(1)/a
    k=np.where((u>=0)&(v>=0)&(u+v<=1)&(t>0)&(t<maxd))[0]
    if not len(k): return None
    t0=t[k].min(); return t0,bool((WN[k[t[k]<t0+2]]@d<0).any())
d=open(f'{ARC}/course.kmp','rb').read(); n,hl=struct.unpack('>HH',d[8:12]); S={}
for o in struct.unpack(f'>{n}I',d[16:16+4*n]): t=d[hl+o:hl+o+4].decode(); S[t]=(struct.unpack('>H',d[hl+o+4:hl+o+6])[0],hl+o+8)
rows=lambda t,f,sz:[struct.unpack_from(f,d,S[t][1]+sz*i) for i in range(S[t][0])]
E=np.array(rows('ENPT','>4f4x',20)); G=rows('ENPH','>16B',16); ROAD={0,6,7}
worst=1e9
for g in G:
    pts=E[g[0]:g[0]+g[1]]; paths=[pts]+[np.stack([pts[-1],E[G[j][0]]]) for j in g[8:14] if j!=255]
    for pp in paths:
        for a,b in zip(pp[:-1],pp[1:]):
            L=np.linalg.norm(b[:3]-a[:3]); dr=(b[:3]-a[:3])/L; sd=np.array([dr[2],0,-dr[0]])
            for s in np.arange(0,L,120):
                p=a[:3]+dr*s; 
                for w in(-300,0,300):
                    r=ground(p+sd*w,500)
                    if r is None or r[1] not in ROAD: fail('KI-Route',np.round(p),'seitlich',w,'->',r)
                r=ground(p,500); o=np.array([p[0],(r[0] if r else p[1])+150,p[2]])
                h=ray(o,dr,min(L,600))
                if h: fail('Wand quer zur Route bei',np.round(p),h)
                for sg in(1,-1):
                    hs=[x for x in(ray(o+np.array([0,dy,0]),sd*sg,40000) for dy in(0,700,1500)) if x]; h=min(hs,key=lambda x:x[0]) if hs else None  # mehrere Hoehen: Gefaelle
                    if h is None: fail('keine Seitenwand',np.round(p),sg)
                    else:
                        worst=min(worst,h[0])
                        if not h[1]: fail('Wand zeigt nach aussen',np.round(p),sg,h)
print('KI-Routen:',len(E),'Punkte,',len(G),'Gruppen; kleinster Wandabstand %.0f'%worst)
for t,f,sz in(('GOBJ','>4x3f44x',60),('JGPT','>3f16x',28),('KTPT','>3f16x',28)):
    for i,p in enumerate(rows(t,f,sz)):
        r=ground(np.array(p))
        if r is None or r[1] not in ROAD or not -5<p[1]-r[0]<260: fail(t,i,np.round(p),r)
    print(t,S[t][0],'geprueft')
# Startaufstellung: 12 Plaetze hinter der Linie
k=rows('KTPT','>6f4x',28)[0]; y=np.radians(k[4]); fw=np.array([np.sin(y),0,np.cos(y)]); rt=np.array([-fw[2],0,fw[0]])
for i in range(12):
    p=np.array(k[:3])-fw*(i*300)+rt*(((i%4)-1.5)*500); r=ground(p,400)
    if r is None or r[1] not in ROAD: fail('Startplatz',i,r)
# Checkpoints: Fahrt entlang aller Gruppenwege (Mitte und seitlich versetzt); der Abschnitt darf nur bleiben oder zum Nachfolger wechseln
C=np.array(rows('CKPT','>4f4x',20)); nC=len(C); CH=rows('CKPH','>16B',16); cr=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]; NXT={}; key=[x[1] for x in rows('CKPT','>16x4b',20)]
for g in CH:
    for i in range(g[0],g[0]+g[1]): NXT[i]=[i+1] if i<g[0]+g[1]-1 else [CH[j][0] for j in g[8:14] if j!=255]
def inside(i,j,p):
    a,b=C[i],C[j]; Q=np.array([a[:2],a[2:],b[2:],b[:2]]); s=cr(np.roll(Q,-1,0)-Q,p-Q); return (s>=0).all() or (s<=0).all()
for i in NXT:
    for j in NXT[i]:   # Viereck darf sich nicht ueberschlagen
        a,b=C[i],C[j]; Q=np.array([a[:2],a[2:],b[2:],b[:2]]); e=np.roll(Q,-1,0)-Q; z=cr(e,np.roll(e,-1,0))
        if not((z>=0).all() or (z<=0).all()): fail('Checkpoint-Viereck verdreht',i,j)
at=lambda p,c:[j for j in dict.fromkeys([c]+NXT[c]+[k for n in NXT[c] for k in NXT[n]]) if any(inside(j,k,p) for k in NXT[j])]
def drive(gs,off):
    pts=np.concatenate([E[G[g][0]:G[g][0]+G[g][1],:3] for g in gs]); pts=np.vstack([pts,pts[:1]]); c=next((j for j in NXT for k in NXT[j] if inside(j,k,pts[0][[0,2]])),0); keys=[]; L=0
    for a,b in zip(pts[:-1],pts[1:]):
        d=b-a; n=np.linalg.norm(d); L+=n; r=np.array([-d[2],d[0]])/np.hypot(d[0],d[2])
        for t in np.arange(0,1,100/n):
            f=at((a+d*t)[[0,2]]+r*off,c)
            if not f and any(inside(j,c,(a+d*t)[[0,2]]+r*off) for j in NXT if c in NXT[j]): continue   # Knick der versetzten Linie
            if not f: fail('Checkpoint verloren',gs,off,'nach',c,np.round(a+d*t)); return
            if c not in f: c=f[0]
            if key[c]>=0 and(not keys or keys[-1]!=key[c]): keys.append(key[c])
    want=[k for k in range(max(key)+1)]; 
    if keys[:1]!=[0]: keys=[0]+keys
    if keys not in(want,want+[0]): fail('Schluessel-Checkpoints',gs,off,keys)
    if off==0: print('Weg',gs,'Laenge %.0f, Schluessel'%L,keys)
def ways(g=0,w=(0,)):
    for j in G[g][8:14]:
        if j==0: yield w
        elif j!=255: yield from ways(j,w+(j,))
for w in ways():
    for off in(-1300,0,1300): drive(w,off)
print('CKPT',nC,'geprueft')
# Sprungsimulation von allen Rampen (Tempo in Einheiten/Frame, Schwerkraft 1.3)
for ty,nm in((7,'Rampe'),):
    k=np.where((F==ty)&(N[:,1]>.5))[0]
    if not len(k): continue
    q=np.unique(np.round(P[k].reshape(-1,3)),axis=0); top=q[np.argmax(q[:,1])]; q2=q[q[:,1]>top[1]-5]; m=q2.mean(0); lowm=q[q[:,1]<q[:,1].min()+5].mean(0); dr=m-lowm; ln=np.hypot(dr[0],dr[2]); h=dr/ln
    for v in(80,95,110,125):
        for off in(-900,0,900):
            p=m+np.array([h[2],0,-h[0]])*off+np.array([0,20,0]); vy=v*h[1]; fr=0
            while True:
                p=p+np.array([h[0]*v,vy,h[2]*v]); vy-=1.3; fr+=1; r=ground(p,-vy+30)
                if r and p[1]<=r[0]: break
                if fr>400: r=None; break
            print(f'{nm} v={v} seitl={off}: Landung nach {fr} Frames, Typ {r and r[1]}') if off==0 else None
            if (r is None or r[1] not in ROAD): fail('Sprung landet falsch',v,off,r)
print('ERGEBNIS:','OK' if not bad else f'{bad} Fehler'); sys.exit(bool(bad))
