#!/usr/bin/env python3
"""Liest die fertigen BRRES-Dateien einer entpackten Strecke und schreibt sie als Szene fuer den Vorschau-Renderer."""
import sys, json, base64, io, struct
import numpy as np
from PIL import Image
from nw4r import *
def load(path,out,prefix):
    d=open(path,'rb').read(); b=read_brres(d); m=next(iter(b['3DModels(NW4R)'].values())); off=[u32(d,m+16+4*i) for i in range(14)]
    sec=lambda i:read_dict(d,m+off[i]) if off[i] else []
    V=[x for _,x in sec(2)]; C=[x for _,x in sec(4)]; T=[x for _,x in sec(5)]; bones=[]
    ba=[o for _,o in sec(1)]
    for n,o in sec(1):
        p=s32(d,o+0x5c); bones.append(dict(name=n,parent=ba.index(o+p) if p else -1,t=list(struct.unpack_from('>3f',d,o+0x38)),node=u32(d,o+0x10)))
    node={x['node']:i for i,x in enumerate(bones)}
    mats=[]
    for n,o in sec(8):
        r=o+u32(d,o+0x30); q=o+u32(d,o+0x3c); a=d[q+2:q+5].hex(); bl=d[q+19]&1
        mats.append(dict(name=n,tex=prefix+name_at(d,r+u32(d,r)),wrap=[u32(d,r+0x18),u32(d,r+0x1c)],cut=a!='3f0000',blend=int(bl),minf=u32(d,r+0x20)))
    # Zeichenliste
    ds=dict(sec(0)); draws=[]
    for k in('DrawOpa','DrawXlu'):
        if k in ds:
            p=ds[k]
            while d[p]!=1: mi,oi,bi,_=struct.unpack_from('>HHHB',d,p+1); draws.append((oi,mi,bi)); p+=8
    objs=[None]*len(sec(10)); P=[o for _,o in sec(10)]
    for oi,mi,bi in draws:
        o=P[oi]; lo,hi=u32(d,o+0xc),u32(d,o+0x10); sz=lambda k:{2:1,3:2,0:0}[k]; s=[sz(lo>>9&3),sz(lo>>13&3),sz(hi&3)]
        v,c,t=V[u16(d,o+0x48)],C[u16(d,o+0x4c)],T[u16(d,o+0x50)]; vb=np.frombuffer(d,'>f4',u16(d,v+0x1e)*3,v+u32(d,v+8)).reshape(-1,3); cb=np.frombuffer(d,'u1',u16(d,c+0x1e)*4,c+u32(d,c+8)).reshape(-1,4)
        ty=u32(d,t+0x18); n=u16(d,t+0x1e); tb=np.frombuffer(d,'>f4',n*2,t+0x40).reshape(-1,2) if ty==4 else np.frombuffer(d,'>i2',n*2,t+0x40).reshape(-1,2)/2.0**d[t+0x1c]
        p=o+0x24+u32(d,o+0x2c); e=p+u32(d,o+0x24); st=sum(s); I=[]
        while p<e and d[p]:
            op=d[p]&0xf8; c_=u16(d,p+1); p+=3; raw=np.frombuffer(d,'u1',c_*st,p).reshape(c_,st).astype(int); p+=c_*st; k=0; cols=[]
            for z in s: cols.append(raw[:,k] if z==1 else raw[:,k]*256+raw[:,k+1]); k+=z
            a=np.stack(cols,1)
            if op==0x90: I.append(a.reshape(-1,3,3))
            elif op==0x98: I.append(np.stack([a[[i,i+1,i+2]] if i%2==0 else a[[i+1,i,i+2]] for i in range(c_-2)]))
            else: raise ValueError(hex(op))
        I=np.concatenate(I).reshape(-1,3); enc=lambda x,ty:base64.b64encode(x.astype(ty).tobytes()).decode()
        out['objs'].append(dict(set=prefix,mat=len(out['mats'])+mi,bone=node[bi],pos=enc(vb[I[:,0]],'<f4'),col=enc(cb[I[:,1]][:,:3],'u1'),uv=enc(tb[I[:,2]],'<f4')))
    out['mats']+=mats; out['bones'][prefix]=bones
    for n,o in b['Textures(NW4R)'].items():
        f=io.BytesIO(); Image.fromarray(decode_tex(d,o),'RGBA').save(f,'PNG'); out['tex'][prefix+n]=base64.b64encode(f.getvalue()).decode()
    def kk(o): n=u16(d,o); return [list(struct.unpack_from('>3f',d,o+8+12*i)) for i in range(n)]
    for o in b.get('AnmTexSrt(NW4R)',{}).values():
        out['srtFrames']=u16(d,o+0x20)
        for n,e in read_dict(d,o+u32(d,o+0x10)):
            q=e+u32(d,e+0xc); fl=u32(d,q); r=[0,0]; p=q+4
            assert fl&0xe6==0xe6
            for j in(0,1):
                if fl&8: break
                if fl&(0x100<<j): r[j]=struct.unpack_from('>f',d,p)[0]
                else: r[j]=kk(p+u32(d,p))
                p+=4
            out['srt'][n]=r
    for o in b.get('AnmChr(NW4R)',{}).values():
        out['chrFrames']=u16(d,o+0x20)
        for n,e in read_dict(d,o+u32(d,o+0x10)):
            fl=u32(d,e+4); r=[]; p=e+8
            for grp in(16,19):
                ex=fl>>(23 if grp==16 else 24)&1
                for j in range(3):
                    if not ex: r.append(0.0); continue
                    r.append(struct.unpack_from('>f',d,p)[0] if fl>>(grp+j)&1 else kk(e+u32(d,p))); p+=4
            out['chr'][n]=r
if __name__=='__main__':
    arc,dst=sys.argv[1:3]; out=dict(objs=[],mats=[],bones={},tex={},srt={},chr={},srtFrames=240,chrFrames=240)
    load(f'{arc}/vrcorn_model.brres',out,'sky:'); load(f'{arc}/course_model.brres',out,'course:'); json.dump(out,open(dst,'w')); print('Objekte',len(out['objs']),'Texturen',len(out['tex']))
