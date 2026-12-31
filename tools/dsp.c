/* DSP-ADPCM-Encoder (8 Praediktoren je Kanal). gcc -O2 -shared -fPIC -o dsp.so dsp.c -lm */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
static int cl(int v){return v>32767?32767:v<-32768?-32768:v;}
/* Praediktorsatz: LPC 2. Ordnung je Frame, dann k-Means mit Praediktionsfehler als Mass */
void coefs(const int16_t*x,int n,int16_t*out){
  double c[8][2]; int nf=n/14; for(int k=0;k<8;k++){double r=.35+.62*k/7,w=(k%2)?.05:.6; c[k][0]=2*r*cos(w);c[k][1]=-r*r;}
  for(int it=0;it<30;it++){ static double A[8][5]; memset(A,0,sizeof A);
    for(int f=1;f<nf;f++){ const int16_t*p=x+f*14; double r00=1,r01=0,r11=1,b0=0,b1=0,e=0;
      for(int i=0;i<14;i++){double s=p[i],a=p[i-1],b=p[i-2]; r00+=a*a;r01+=a*b;r11+=b*b;b0+=s*a;b1+=s*b;e+=s*s;}
      if(e<100) continue; double be=1e300;int bk=0; for(int k=0;k<8;k++){double u=c[k][0],v=c[k][1],q=e-2*u*b0-2*v*b1+u*u*r00+2*u*v*r01+v*v*r11; if(q<be){be=q;bk=k;}}
      double w=1/(be>e*1e-5?be:e*1e-5); A[bk][0]+=r00*w;A[bk][1]+=r01*w;A[bk][2]+=r11*w;A[bk][3]+=b0*w;A[bk][4]+=b1*w; }
    for(int k=0;k<8;k++){double d=A[k][0]*A[k][2]-A[k][1]*A[k][1]; if(d>1e-9*A[k][0]*A[k][2]&&d>0){c[k][0]=(A[k][3]*A[k][2]-A[k][4]*A[k][1])/d;c[k][1]=(A[k][4]*A[k][0]-A[k][3]*A[k][1])/d;}}
  }
  for(int k=0;k<8;k++)for(int j=0;j<2;j++)out[k*2+j]=cl((int)lround(c[k][j]*2048));
}
/* n Vielfaches von 14 (ausser am Ende); dec = dekodiertes Signal fuer History */
void encode(const int16_t*x,int n,const int16_t*c,uint8_t*out,int16_t*dec){
  int h1=0,h2=0;
  for(int f=0;f*14<n;f++){ double be=1e300; uint8_t bb[8]; int16_t bd[14]; int m=n-f*14<14?n-f*14:14;
    for(int k=0;k<8;k++){ int mx=0,a=h1,b=h2; for(int i=0;i<m;i++){int s=x[f*14+i],e=s-((c[k*2]*a+c[k*2+1]*b)>>11); if(abs(e)>mx)mx=abs(e); b=a;a=s;}
      int s0=0; while(s0<12&&(7<<s0)<mx)s0++; if(s0>0)s0--;
      for(int sc=s0;sc<=12&&sc<=s0+2;sc++){ int p=h1,q=h2; double err=0; uint8_t t[8]={0}; int16_t d[14]={0}; t[0]=k<<4|sc;
        for(int i=0;i<m;i++){ int s=x[f*14+i],pr=c[k*2]*p+c[k*2+1]*q; double v=(s*2048.-pr)/(2048.*(1<<sc)); int nb=(int)lround(v); nb=nb>7?7:nb<-8?-8:nb;
          int o=cl((((nb*(1<<sc))<<11)+1024+pr)>>11); err+=(double)(s-o)*(s-o); d[i]=o; t[1+i/2]|=(nb&15)<<(i%2?0:4); q=p;p=o; if(err>be)break; }
        if(err<be){be=err;memcpy(bb,t,8);memcpy(bd,d,28);} } }
    memcpy(out+f*8,bb,8); memcpy(dec+f*14,bd,m*2); if(m>1){h2=bd[m-2];h1=bd[m-1];} }
}
