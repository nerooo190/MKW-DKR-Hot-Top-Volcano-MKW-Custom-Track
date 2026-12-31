"""Schreiber/Leser fuer die NW4R-Formate von Mario Kart Wii (BRRES, MDL0, TEX0, SRT0, CHR0)."""
import struct
import numpy as np
P=struct.pack
def u32(d,o): return struct.unpack_from('>I',d,o)[0]
def u16(d,o): return struct.unpack_from('>H',d,o)[0]
def s32(d,o): return struct.unpack_from('>i',d,o)[0]
def al(n,a): return (n+a-1)//a*a
def pad(b,a): return b+bytes(al(len(b),a)-len(b))

# ---------------------------------------------------------------- Lesen
def name_at(d,o): return d[o:o+u32(d,o-4)].decode('latin1')
def read_dict(d,o):
    r=[]
    for i in range(1,u32(d,o+4)+1):
        e=o+8+16*i; r.append((name_at(d,o+u32(d,e+8)),o+u32(d,e+12)))
    return r
def read_brres(d):
    return {g:dict(read_dict(d,o)) for g,o in read_dict(d,u16(d,12)+8)}

# ---------------------------------------------------------------- Index-Gruppe (Patricia-Baum)
def _hibit(x):
    n=-1
    while x: x>>=1; n+=1
    return n
def dict_tree(names):
    """liefert [(id,left,right)] inkl. Wurzel"""
    N=[b'']+[n.encode('latin1') for n in names]
    T=[[0xffff,0,0]]+[[0,0,0] for _ in names]
    for ix in range(1,len(N)):
        s=N[ix]; L=len(s)
        ei=L-1; eb=_hibit(s[ei]); e=T[ix]; e[0]=(ei<<3)|eb; e[1]=e[2]=ix
        prev=0; ci=T[0][1]; right=False
        while e[0]<=T[ci][0] and T[prev][0]>T[ci][0]:
            if e[0]==T[ci][0]:
                c=N[ci]; ei=L
                while True:
                    ei-=1
                    if ei<0 or s[ei]!=(c[ei] if ei<len(c) else 0): break
                cb=c[ei] if ei<len(c) else 0
                eb=_hibit(s[ei]^cb); e[0]=(ei<<3)|eb
                if (cb>>eb)&1: e[1]=ix; e[2]=ci
                else: e[1]=ci; e[2]=ix
            v=T[ci][0]>>3
            right = v<L and (s[v]>>(T[ci][0]&7))&1
            prev=ci; ci=T[ci][2] if right else T[ci][1]
        c=N[ci]
        if len(c)==L and (c[ei]>>eb)&1: e[2]=ci
        else: e[1]=ci
        if right: T[prev][2]=ix
        else: T[prev][1]=ix
    return T
def dict_find(names,T,q):
    """Suche wie ResDic::Find im Spiel (zur Selbstpruefung)"""
    s=q.encode('latin1'); p=T[0]; ci=p[1]
    while p[0]>T[ci][0]:
        i=T[ci][0]>>3; r= i<len(s) and (s[i]>>(T[ci][0]&7))&1
        p=T[ci]; ci=p[2] if r else p[1]
    return ci-1 if ci and names[ci-1]==q else None

class Blob:
    """Bytepuffer mit String-Verweisen (Position, Basis, Name)"""
    def __init__(s,b=b''): s.b=bytearray(b); s.fix=[]
    def __len__(s): return len(s.b)
    def put(s,b,a=4):
        while len(s.b)%a: s.b.append(0)
        o=len(s.b)
        if isinstance(b,Blob):
            s.fix+=[(p+o,q+o,n) for p,q,n in b.fix]; b=b.b
        s.b+=b; return o
    def w32(s,o,v): struct.pack_into('>I',s.b,o,v&0xffffffff)
    def name(s,pos,base,n): s.fix.append((pos,base,n))
    def dict(s,names,a=4):
        T=dict_tree(names)
        for i,n in enumerate(names): assert dict_find(names,T,n)==i,(n,names)
        o=s.put(P('>II',8+16*len(T),len(names)),a)
        for i,(d,l,r) in enumerate(T):
            e=s.put(P('>HHHHII',d,0,l,r,0,0))
            if i: s.name(e+8,o,names[i-1])
        return o
    def dset(s,o,i,target): s.w32(o+8+16*(i+1)+12,target-o)

def build_brres(folders):
    """folders: [(ordner,[(name,Blob,align)])]"""
    B=Blob(b'bres'+P('>HHIHH',0xfeff,0,0,16,1+sum(len(f) for _,f in folders)))
    B.put(b'root'+P('>I',0)); g=B.dict([n for n,_ in folders]); gs=[]
    for i,(n,fs) in enumerate(folders):
        o=B.dict([x[0] for x in fs]); B.dset(g,i,o); gs.append(o)
    B.b=bytearray(pad(bytes(B.b),32)); B.w32(0x14,len(B)-0x10)
    for (n,fs),go in zip(folders,gs):
        for i,(fn,blob,a) in enumerate(fs):
            o=B.put(blob,max(32,a)); B.w32(o+0xc,-o); B.dset(go,i,o)
    B.b=bytearray(pad(bytes(B.b),4)); pool={}
    for n in sorted({n for _,_,n in B.fix}):
        pool[n]=B.put(P('>I',len(n))+n.encode('latin1')+b'\0')+4
    B.b=bytearray(pad(bytes(B.b),32))
    for p,q,n in B.fix: B.w32(p,pool[n]-q)
    B.w32(8,len(B)); return bytes(B.b)

# ---------------------------------------------------------------- Texturen
def cmpr(img):
    """RGBA uint8 (h,w,4) -> CMPR"""
    h,w=img.shape[:2]; H,W=al(h,8),al(w,8)
    a=np.pad(img,((0,H-h),(0,W-w),(0,0)),mode='edge')
    B=a.reshape(H//4,4,W//4,4,4).transpose(0,2,1,3,4).reshape(-1,16,4)
    rgb=B[...,:3].astype(float); op=B[...,3]>127; n=len(B)
    cnt=np.maximum(op.sum(1),1)[:,None]; mean=(rgb*op[...,None]).sum(1)/cnt
    d=(rgb-mean[:,None])*op[...,None]
    cov=np.einsum('nij,nik->njk',d,d)+1e-6*np.eye(3); ax=np.linalg.eigh(cov)[1][:,:,-1]
    t=np.einsum('nij,nj->ni',d,ax); t0=np.where(op,t,1e9).min(1); t1=np.where(op,t,-1e9).max(1)
    none=~op.any(1); t0[none]=t1[none]=0
    span=(t1-t0)/24; hi=mean+ax*(t1-span)[:,None]; lo=mean+ax*(t0+span)[:,None]
    q=lambda c:(np.clip(np.rint(c[:,0]*31/255),0,31).astype(int)<<11)|(np.clip(np.rint(c[:,1]*63/255),0,63).astype(int)<<5)|np.clip(np.rint(c[:,2]*31/255),0,31).astype(int)
    c0,c1=q(hi),q(lo); tr=~op.all(1)
    sw=np.where(tr,c0>c1,c0<c1); c0,c1=np.where(sw,c1,c0),np.where(sw,c0,c1)
    ex=lambda c:np.stack([(c>>11)*255/31,((c>>5)&63)*255/63,(c&31)*255/31],-1)
    e0,e1=ex(c0),ex(c1); four=c0>c1
    pal=np.stack([e0,e1,np.where(four[:,None],(5*e0+3*e1)/8,(e0+e1)/2),np.where(four[:,None],(3*e0+5*e1)/8,1e6)],1)
    ix=((rgb[:,:,None]-pal[:,None])**2).sum(-1).argmin(-1); ix=np.where(op,ix,3)
    bits=(ix.astype(np.uint32)<<(30-2*np.arange(16,dtype=np.uint32))).sum(1).astype('>u4')
    out=np.zeros(n,dtype=[('a','>u2'),('b','>u2'),('c','>u4')]); out['a']=c0; out['b']=c1; out['c']=bits
    out=out.reshape(H//8,2,W//8,2).transpose(0,2,1,3); return out.tobytes()
def rgb5a3(img):
    h,w=img.shape[:2]; a=img.astype(int); op=a[...,3]>=0xe0
    v=np.where(op,0x8000|(a[...,0]>>3<<10)|(a[...,1]>>3<<5)|(a[...,2]>>3),(a[...,3]>>5<<12)|(a[...,0]>>4<<8)|(a[...,1]>>4<<4)|(a[...,2]>>4))
    return v.astype('>u2').reshape(h//4,4,w//4,4).transpose(0,2,1,3).tobytes()
def rgb565(img):
    h,w=img.shape[:2]; a=img.astype(int); v=(a[...,0]>>3<<11)|(a[...,1]>>2<<5)|(a[...,2]>>3)
    return v.astype('>u2').reshape(h//4,4,w//4,4).transpose(0,2,1,3).tobytes()
def ia8(img):
    h,w=img.shape[:2]; a=img.astype(int); v=(a[...,3]<<8)|a[...,0]
    return v.astype('>u2').reshape(h//4,4,w//4,4).transpose(0,2,1,3).tobytes()
FMT={'IA8':(3,ia8),'CMPR':(14,cmpr),'RGB5A3':(5,rgb5a3),'RGB565':(4,rgb565)}
def decode_tex(d,o):
    """erste Mipstufe eines TEX0 -> RGBA"""
    w,h,f=struct.unpack_from('>HHI',d,o+0x1c); p=o+u32(d,o+0x10)
    if f==14:
        b=np.frombuffer(d,dtype=[('a','>u2'),('b','>u2'),('c','>u4')],count=w*h//16,offset=p).reshape(h//8,w//8,2,2).transpose(0,2,1,3).reshape(-1)
        c0,c1=b['a'].astype(int),b['b'].astype(int)
        ex=lambda c:np.stack([(c>>11)*255/31,((c>>5)&63)*255/63,(c&31)*255/31,np.full(len(c),255.)],-1)
        e0,e1=ex(c0),ex(c1); four=(c0>c1)[:,None]
        pal=np.stack([e0,e1,np.where(four,(5*e0+3*e1)/8,(e0+e1)/2),np.where(four,(3*e0+5*e1)/8,(e0+e1)/2*np.array([1,1,1,0]))],1)
        ix=(b['c'][:,None].astype(np.uint32)>>(30-2*np.arange(16,dtype=np.uint32)))&3
        return np.take_along_axis(pal,ix[...,None].astype(int),1).reshape(h//4,w//4,4,4,4).transpose(0,2,1,3,4).reshape(h,w,4).round().astype('uint8')
    if f==3:
        v=np.frombuffer(d,'>u2',w*h,p).astype(int).reshape(h//4,w//4,4,4).transpose(0,2,1,3).reshape(h,w); return np.stack([v&255]*3+[v>>8],-1).astype('uint8')
    if f==4:
        v=np.frombuffer(d,'>u2',w*h,p).astype(int).reshape(h//4,w//4,4,4).transpose(0,2,1,3).reshape(h,w)
        return np.stack([(v>>11)*255//31,(v>>5&63)*255//63,(v&31)*255//31,v*0+255],-1).astype('uint8')
    if f==5:
        v=np.frombuffer(d,'>u2',w*h,p).astype(int).reshape(h//4,w//4,4,4).transpose(0,2,1,3).reshape(h,w); m=v>>15
        r=np.stack([np.where(m,(v>>(10-5*i)&31)*255//31,(v>>(8-4*i)&15)*17) for i in range(3)]+[np.where(m,255,(v>>12&7)*255//7)],-1); return r.astype('uint8')
    raise ValueError(f)
def tex0(name,img,fmt='CMPR',mips=4):
    from PIL import Image
    im=Image.fromarray(img,'RGBA'); w,h=im.size; data=b''; n=0
    while n<mips and min(w>>n,h>>n)>=8:
        m=im if n==0 else im.resize((w>>n,h>>n),Image.BOX)
        data+=FMT[fmt][1](np.asarray(m)); n+=1
    b=Blob(b'TEX0'+P('>IIIII',0x40+len(data),3,0,0x40,0)+P('>IHHIIff',0,w,h,FMT[fmt][0],n,0.0,float(n-1)))
    b.name(0x14,0,name); b.b=bytearray(pad(bytes(b.b),0x40)); b.put(data); return b

# ---------------------------------------------------------------- Animationen
def keys(frames,scale):
    """[(frame,wert)] -> I12-Block; Tangenten als zentrale Differenzen"""
    k=np.array(frames,float); f,v=k[:,0],k[:,1]
    t=np.gradient(v,f) if len(k)>2 else np.full(len(k),(v[-1]-v[0])/(f[-1]-f[0]))
    if len(k)>2 and abs(v[0]-v[-1])<1e-4: t[0]=t[-1]=(v[1]-v[-2])/(f[1]-f[0]+f[-1]-f[-2])
    return P('>HHf',len(k),0,scale)+b''.join(P('>fff',*x) for x in zip(f,v,t))
def srt0(name,nf,mats):
    """mats: {material:(du,dv)} – ganzzahlige Verschiebung je Schleife"""
    b=Blob(b'SRT0'+P('>IIIII',0,5,0,0x2c,0)+P('>IIHHII',0,0,nf,len(mats),0,1)); b.name(0x18,0,name)
    b.b=bytearray(b.b[:0x2c]); g=b.dict(list(mats))
    for i,(m,(du,dv)) in enumerate(mats.items()):
        fl=0x3f7
        if du: fl&=~0x100
        if dv: fl&=~0x200
        e=b.put(P('>IIII',0,1,0,16)+P('>III',fl,0,0)); b.name(e,e,m); b.dset(g,i,e)
        for j,x in enumerate((du,dv)):
            if x: q=b.put(keys([(0,0),(nf,x)],1/nf)); b.w32(e+20+4*j,q-(e+20+4*j))
    b.w32(4,len(b)); return b
def chr0(name,nf,bones):
    """bones: {knochen:{'r':(x,y,z),'t':(x,y,z)}} – Zahl = fest, Liste [(frame,wert)] = animiert"""
    b=Blob(b'CHR0'+P('>IIIII',0,5,0,0x2c,0)+P('>IIHHII',0,0,nf,len(bones),1,0)); b.name(0x18,0,name)
    b.b=bytearray(b.b[:0x2c]); g=b.dict(list(bones))
    for i,(n,c) in enumerate(bones.items()):
        ch=list(c['r'])+list(c['t']); fl=0xd980e019
        for j,x in enumerate(ch):
            if not isinstance(x,list): fl|=1<<(16+j)
        e=b.put(P('>II',0,fl)+bytes(24)); b.name(e,e,n); b.dset(g,i,e)
        for j,x in enumerate(ch):
            if isinstance(x,list): q=b.put(keys(x,1/nf)); b.w32(e+8+4*j,q-e)
            else: struct.pack_into('>f',b.b,e+8+4*j,x)
    b.w32(4,len(b)); return b

# ---------------------------------------------------------------- MDL0
class Template:
    """Material-, Shader- und Objektkopf-Vorlagen aus einem vorhandenen MDL0"""
    def __init__(s,d,mat=None):
        m=next(iter(read_brres(d)['3DModels(NW4R)'].values())); off=[u32(d,m+16+4*i) for i in range(14)]
        mats=dict(read_dict(d,m+off[8])); sh=dict(read_dict(d,m+off[9])); ob=dict(read_dict(d,m+off[10])); mat=mat or next(iter(mats))
        o=mats[mat]; s.mat=bytes(d[o:o+u32(d,o)]); s.texref=u32(s.mat,0x30); o=sh[mat]; s.sh=bytes(d[o:o+u32(d,o)])
        o=ob[mat] if mat in ob else next(iter(ob.values())); s.obj=bytes(d[o:o+0x24+u32(d,o+0x2c)-0]); s.objsize=0x24+u32(d,o+0x2c)
def mdl0(name,bones,mats,objs,tpl):
    """bones: [(name,parent|-1,(x,y,z))]; mats: [{'name','tex','cull','alpha':opaque|cut|blend,'wrap'}]
    objs: [{'name','mat','bone','pos','col','uv','tri'}] (tri: (n,3,k) Indizes pos[,col,uv])"""
    B=Blob(b'MDL0'+P('>II',0,11)+bytes(4+14*4+4)); B.name(0x48,0,name); H=len(B)
    allp=np.concatenate([o['pos']+np.array(world_pos(bones,o['bone'])) for o in objs]); mn,mx=allp.min(0),allp.max(0)
    B.put(P('>IiIIIIIIII',0x40,-H,0,0,sum(len(o['tri'])*3 for o in objs),sum(len(o['tri']) for o in objs),0,len(bones),0x01000000,0x40)+P('>6f',*mn,*mx))
    B.put(P('>I',len(bones))+b''.join(P('>I',i) for i in range(len(bones))))
    sec=lambda i,o:B.w32(0x10+4*i,o)
    has=lambda k:any(o.get(k) is not None for o in objs)
    defs=['NodeTree','DrawOpa']+(['DrawXlu'] if any(m.get('alpha')=='blend' for m in mats) else [])
    texs=[]; [texs.append(m['tex']) for m in mats if m.get('tex') and m['tex'] not in texs]
    D={}; D[0]=B.dict(defs); D[1]=B.dict([b[0] for b in bones]); D[2]=B.dict([o['name'] for o in objs])
    if has('col'): D[4]=B.dict([o['name'] for o in objs])
    if has('uv'): D[5]=B.dict([o['name']+'#0' for o in objs])
    D[8]=B.dict([m['name'] for m in mats]); D[9]=B.dict([m['name'] for m in mats]); D[10]=B.dict([o['name'] for o in objs])
    if texs: D[11]=B.dict(texs)
    for i,o in D.items(): sec(i,o)
    links={t:[k for k,m in enumerate(mats) if m.get('tex')==t] for t in texs}; lo={}
    for i,t in enumerate(texs): lo[t]=B.put(P('>I',len(links[t]))+bytes(8*len(links[t]))); B.dset(D[11],i,lo[t])
    o=B.put(b''.join(P('>BHH',2,i,max(p,0)) for i,(_,p,_) in enumerate(bones))+b'\1'); B.dset(D[0],0,o)
    order=lambda blend:b''.join(P('>BHHHB',4,o['mat'],i,o['bone'],0) for i,o in sorted(enumerate(objs),key=lambda q:q[1]['mat']) if (mats[o['mat']].get('alpha')=='blend')==blend)+b'\1'
    B.dset(D[0],1,B.put(order(False),1))
    if len(defs)>2: B.dset(D[0],2,B.put(order(True),1))
    # Knochen
    b0=al(len(B),4); at=[b0+0xd0*i for i in range(len(bones))]
    for i,(n,p,t) in enumerate(bones):
        kids=[k for k,b in enumerate(bones) if b[1]==i]; sib=[k for k,b in enumerate(bones) if b[1]==p and p>=0]
        rel=lambda k:at[k]-at[i]
        q=sib.index(i) if sib else 0; w=world_pos(bones,i)
        fl=0x31e if i==0 else (0x11c if n.startswith('pos') else 0x318)
        B.put(P('>IiIIIIII',0xd0,-at[i],0,i,i,fl,0,0)+P('>9f',1,1,1,0,0,0,*t)+P('>6f',*(list(mn)+list(mx) if i==0 else [0]*6))
          +P('>iiii',rel(p) if p>=0 else 0,rel(kids[0]) if kids else 0,rel(sib[q+1]) if sib and q+1<len(sib) else 0,rel(sib[q-1]) if sib and q>0 else 0)+P('>I',0)
          +P('>12f',1,0,0,w[0],0,1,0,w[1],0,0,1,w[2])+P('>12f',1,0,0,-w[0],0,1,0,-w[1],0,0,1,-w[2]))
        B.name(at[i]+8,at[i],n); B.dset(D[1],i,at[i])
    assert len(B)==b0+0xd0*len(bones)
    # Materialien
    mo=[]
    for i,m in enumerate(mats):
        t=tpl.mat; o=B.put(t)
        # Die Display-Liste muss auf 32 Byte (relativ zur Datei) liegen
        dl=u32(tpl.mat,0x3c); shift=(-(o+dl))%32
        if shift: B.b=B.b[:o]+bytes(shift); o=B.put(t)
        mo.append(o); B.w32(o+4,-o); B.name(o+8,o,m['name']); B.w32(o+0xc,i); B.dset(D[8],i,o)
        a=m.get('alpha','opaque'); B.w32(o+0x10,0x80000000 if a=='blend' else 0)
        B.w32(o+0x18,m.get('cull',0)); q=o+dl
        assert B.b[q:q+2]==b'\x61\xf3'
        if a=='cut': B.b[q+2:q+5]=bytes.fromhex('3e0080'); B.b[o+0x1c]=0
        if a=='blend': assert B.b[q+9]==0x17 and B.b[q+19]==0xa0; B.b[q+9]=0x07; B.b[q+19]=0xa1   # ZMODE ohne Schreiben, SRCALPHA/INVSRCALPHA
        if m.get('tex'):
            r=o+0x418; B.name(r,r,m['tex']); wr=m.get('wrap',(1,1)); B.w32(r+0x18,wr[0]); B.w32(r+0x1c,wr[1]); B.w32(r+0x20,m.get('minf',5)); 
            k=lo[m['tex']]; j=links[m['tex']].index(i); B.w32(k+4+8*j,o-k); B.w32(k+8+8*j,r-k)
    so=B.put(tpl.sh,32); B.w32(so+4,-so)
    for i,x in enumerate(mo): B.w32(x+0x28,so-x); B.dset(D[9],i,so)
    # Objekte
    for i,ob in enumerate(objs):
        tri=ob['tri']; n=len(tri)*3; att=tri.reshape(n,-1).astype('>u2'); dl=b''
        for k in range(0,n,65520): dl+=P('>BH',0x90,min(n-k,65520))+att[k:k+65520].tobytes()
        used=len(dl); dl=pad(dl,32); t=bytearray(tpl.obj[:tpl.objsize]); o=B.put(t,32); assert (o+tpl.objsize)%32==0
        B.put(dl,1); B.w32(o,tpl.objsize+len(dl)); B.w32(o+4,-o); B.w32(o+8,ob['bone']); B.w32(o+0x24,len(dl)); B.w32(o+0x28,len(dl))
        B.name(o+0x38,o,ob['name']); B.w32(o+0x3c,i); B.w32(o+0x40,n); B.w32(o+0x44,n//3); B.dset(D[10],i,o)
        struct.pack_into('>H',B.b,o+0x48,i)
        if ob.get('col') is not None: struct.pack_into('>H',B.b,o+0x4c,i); struct.pack_into('>H',B.b,o+0x50,i)
    B.put(b'',32); 
    def buf(kind,i,nm,arr,flags):
        data=arr.astype('>f4').tobytes() if kind!=4 else arr.astype('uint8').tobytes()
        data=pad(data,32); mm=P('>6f',*arr.min(0),*arr.max(0)) if kind==2 else (P('>4f',*arr.min(0),*arr.max(0)) if kind==5 else b'')
        o=B.put(pad(P('>IiII',0x40+len(data),0,0x40,0)+P('>I',i)+flags+P('>H',len(arr))+mm,0x40)+data,32)
        B.w32(o+4,-o); B.name(o+0xc,o,nm); B.dset(D[kind],i,o)
    for i,ob in enumerate(objs): buf(2,i,ob['name'],ob['pos'],P('>IIBB',1,4,0,12))
    if 4 in D:
        for i,ob in enumerate(objs): buf(4,i,ob['name'],ob['col'],P('>IIBB',1,5,4,0))
    if 5 in D:
        for i,ob in enumerate(objs): buf(5,i,ob['name']+'#0',ob['uv'],P('>IIBB',1,4,0,8))
    B.b=bytearray(pad(bytes(B.b),32)); B.w32(4,len(B)); return B
def world_pos(bones,i):
    x=np.zeros(3)
    while i>=0: x=x+np.array(bones[i][2],float); i=bones[i][1]
    return x
