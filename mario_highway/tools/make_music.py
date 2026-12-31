#!/usr/bin/env python3
"""Mario Highway / Mario Beach (Arcade GP): Musik -> BRSTM fuer Luigis Piste. Aufruf: make_music.py <musik> <ausgabe> <tmp>
Das Stueck wiederholt sich selbst nach 73,8613 s; genau diese Laenge wird zur Schleife (mit kurzer Ueberblendung)."""
import sys, os
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','tools'))
import importlib.util
sp_=importlib.util.spec_from_file_location('mm',os.path.join(sys.path[0],'make_music.py')); mm=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(mm)
SRC,OUT,TMP=sys.argv[1:4]; PER=2363561; mm.setup(TMP); os.makedirs(OUT,exist_ok=True)
for nm,sp in(('n',1.0),('f',1.1)):
    x=mm.decode(SRC,sp); per=round(PER/sp); st=10*mm.SB; e=st+per; y=x[:e].copy(); n=9600; w=(np.arange(n)/n)[:,None]
    y[e-n:]=x[e-n:e]*(1-w)+x[st-n:st]*w; pk=np.abs(y).max(); y*=min(1,32000/pk)
    print(nm,'Spitze %.0f'%pk,'%.2f s'%mm.brstm(y,st,f'{OUT}/n_Circuit32_{nm}.brstm'),'Schleife',st,'->',e)
