#!/usr/bin/env python3
"""MP3 -> BRSTM (Stereo, DSP-ADPCM, nahtlose Schleife). Aufruf: make_music.py <mp3> <ausgabeordner> <tmp>
Das Stueck laeuft auf einem 1,92-s-Taktraster; der Schlussakkord sitzt auf Takt 65. Die Schleife umfasst
66 Takte (126,72 s), der Ausklang liegt ueber dem Neubeginn."""
import sys, struct, subprocess, ctypes, os
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); SR=32000; BS=0x2000; SB=14336
D=None
def setup(tmp):
    global D
    subprocess.run(['gcc','-O2','-shared','-fPIC','-o',f'{tmp}/dsp.so',f'{HERE}/dsp.c','-lm'],check=True); D=ctypes.CDLL(f'{tmp}/dsp.so')
def decode(mp3,speed):
    af=f'aresample=44100,asetrate={round(44100*speed)},aresample={SR}:filter_size=64'
    r=subprocess.run(['ffmpeg','-v','error','-i',mp3,'-map','0:a','-af',af,'-ac','2','-f','f32le','-'],capture_output=True,check=True).stdout
    return np.frombuffer(r,'<f4').reshape(-1,2)*32768.
def looped(x,period,start):
    n=start+period; y=np.zeros((n,2)); y[:period]=x[:period]; y[period:]=x[:start]; t=x[period:]; y[period:period+len(t)]+=t; return y
def brstm(y,ls,path):
    y=np.clip(np.round(y),-32768,32767).astype('<i2'); n=len(y); nb=-(-n//SB); ln=n-(nb-1)*SB; lb=-(-ln//14)*8; lp=-(-lb//32)*32; assert ls%SB==0
    ch=[]
    for c in(0,1):
        x=np.ascontiguousarray(y[:,c]); co=np.zeros(16,'<i2'); o=np.zeros((-(-n//14))*8,'u1'); d=np.zeros(n,'<i2'); p=lambda a:a.ctypes.data_as(ctypes.c_void_p)
        D.coefs(p(x),n,p(co)); D.encode(p(x),n,p(co),p(o),p(d)); ch.append((co,o,d)); e=x.astype(float)-d; print(path.split('/')[-1],'Kanal',c,'SNR %.1f dB'%(10*np.log10((x.astype(float)**2).sum()/(e**2).sum())))
    al=lambda b,a:b+b'\0'*(-len(b)%a); ref=lambda o,t=0:struct.pack('>BBHI',1,t,0,o)
    adpc=b''.join(struct.pack('>hh',int(d[i*SB-1]) if i else 0,int(d[i*SB-2]) if i else 0) for i in range(nb) for _,_,d in ch); adpc=al(b'ADPC'+struct.pack('>I',0)+adpc,32); adpc=adpc[:4]+struct.pack('>I',len(adpc))+adpc[8:]
    info=0x18; trk=info+0x34; chs=trk+4+8+12; body0=lambda doff:struct.pack('>BBBBHHIIIIIIIIIII',2,1,2,0,SR,0,ls,n,doff,nb,BS,SB,lb,ln,lp,SB,4)
    assert len(body0(0))==0x34
    t=struct.pack('>BBH',1,1,0)+ref(trk+12,1)+struct.pack('>BBHIBBBB',127,64,0,0,2,0,1,0); c=struct.pack('>I',2<<24); ci=chs+4+16; c+=ref(ci)+ref(ci+0x38)
    for k,(co,o,d) in enumerate(ch):
        c+=ref(ci+k*0x38+8)+co.astype('>i2').tobytes()+struct.pack('>HHhhHhhH',0,o[0],0,0,o[ls//14*8],int(d[ls-1]),int(d[ls-2]),0)
    head=lambda doff:(lambda b:b[:4]+struct.pack('>I',len(b))+b[8:])(al(b'HEAD'+b'\0'*4+ref(info)+ref(trk)+ref(chs)+body0(doff)+t+c,32))
    hl=len(head(0)); do=0x40+hl+len(adpc); dat=bytearray()
    for i in range(nb):
        for _,o,_ in ch: b=o[i*BS:(i+1)*BS].tobytes(); dat+=b if i<nb-1 else al(b,32)
    data=b'DATA'+struct.pack('>II',len(dat)+0x20,0x18)+b'\0'*20+dat; tot=do+len(data)
    hdr=al(b'RSTM\xfe\xff\1\0'+struct.pack('>IHH6I',tot,0x40,2,0x40,hl,0x40+hl,len(adpc),do,len(data)),0x40)
    open(path,'wb').write(hdr+head(do+0x20)+adpc+data); return n/SR
if __name__=='__main__':
    MP3,OUT,TMP=sys.argv[1:4]; setup(TMP); PER=int(126.72*SR); os.makedirs(OUT,exist_ok=True)
    for nm,sp in(('n',1.0),('f',1.1)):
        x=decode(MP3,sp); per=round(PER/sp); st=10*SB; y=looped(x,per,st); pk=np.abs(y).max(); y*=min(1,32000/pk); print(nm,'Spitze %.0f'%pk,'%.2f s'%brstm(y,st,f'{OUT}/n_Daisy32_{nm}.brstm'),'Schleife',st,'->',len(y))
