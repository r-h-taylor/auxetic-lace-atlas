// Every 4-valent net on a repeating cell with n joints, listed by topology.
// A net is a map on the torus, stored by its darts: joint v owns darts 4v..4v+3 in counterclockwise order and al[d] is the
// dart at the other end of d. Rooted maps are grown dart by dart; the open boundary is tracked, so only genus 1 is reached.
// Nets are counted up to isomorphism: choice of cell, shear, rotation and mirror image do not matter.
// Usage: enumerate n minface [out.txt]    minface 3 = nets with straight edges, 1 = loops and double edges allowed (check only)
// Prints: n minface rooted maps primitive workable workable_primitive laces weighted_all weighted_primitive
// Each output line: n primitive smoothings symmetries proper_symmetries al[0],al[1],... x0:y0,x1:y1,... (cell shift of each dart)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define M 48
static int n,D,minf; static int al[M],nx[M],pv[M],g[M]; static long long rooted,maps_all,maps_prim,work_all,work_prim,laces,states_tot;
static double Wall,Wprim; static FILE*out;
static inline int step(int d,int k,int s){return (d&~3)|((d+s*k)&3);}
static int cmpcode(int r,int s,int*img){ // -1 smaller, 0 equal, 1 larger; img: label->dart
  int ent[M/4],lab[M/4];memset(lab,-1,sizeof lab);int c=0;ent[c]=r;lab[r>>2]=c++;
  for(int k=0;k<D;k++){int v=k>>2;int d=step(ent[v],k&3,s);img[k]=d;int a=al[d],w=a>>2;
    if(lab[w]<0){lab[w]=c;ent[c++]=a;}
    int off=(s*((a&3)-(ent[lab[w]]&3)))&3;int code=4*lab[w]+off;
    if(code<al[k])return -1;if(code>al[k])return 1;}
  return 0;}
static int hx[M],hy[M]; // cell shift of each dart
static void homology(){ // closed integer 1-form pair: zero on tree, unit on the two leftover edges
  int intree[M]={0},seen[M/4]={0},st[M/4],sp=0;st[sp++]=0;seen[0]=1;
  while(sp){int v=st[--sp];for(int i=0;i<4;i++){int d=4*v+i,w=al[d]>>2;if(!seen[w]){seen[w]=1;intree[d]=intree[al[d]]=1;st[sp++]=w;}}}
  int f[M];memset(f,-1,sizeof f);int F=0;
  for(int d=0;d<D;d++)if(f[d]<0){int e=d;do{f[e]=F;int a=al[e];e=step(a,1,1);}while(e!=d);F++;}
  int fs[M]={0},co[M]={0};fs[0]=1;int ch=1;while(ch){ch=0;for(int d=0;d<D;d++)if(!intree[d]&&!co[d]&&fs[f[d]]&&!fs[f[al[d]]]){fs[f[al[d]]]=1;co[d]=co[al[d]]=1;ch=1;}}
  int known[M];int k=0;for(int d=0;d<D;d++){hx[d]=hy[d]=0;known[d]=intree[d];}
  for(int d=0;d<D;d++)if(!intree[d]&&!co[d]&&!known[d]){int a=al[d];if(k==0){hx[d]=1;hx[a]=-1;}else{hy[d]=1;hy[a]=-1;}known[d]=known[a]=1;k++;}
  if(k!=2){fprintf(stderr,"genus error %d F=%d\n",k,F);exit(1);}
  ch=1;while(ch){ch=0;for(int q=0;q<F;q++){int u=-1,c=0,sx=0,sy=0;for(int d=0;d<D;d++)if(f[d]==q){if(!known[d]){u=d;c++;}else{sx+=hx[d];sy+=hy[d];}}
    if(c==1){int a=al[u];hx[u]=-sx;hy[u]=-sy;hx[a]=sx;hy[a]=sy;known[u]=known[a]=1;ch=1;}}}
  for(int d=0;d<D;d++)if(!known[d]){fprintf(stderr,"unsolved\n");exit(1);}
  for(int q=0;q<F;q++){int sx=0,sy=0;for(int d=0;d<D;d++)if(f[d]==q){sx+=hx[d];sy+=hy[d];}if(sx||sy){fprintf(stderr,"not closed\n");exit(1);}}
}
static int simplecover(){for(int v=0;v<n;v++)for(int i=0;i<4;i++){int d=4*v+i;int w=al[d]>>2;if(w==v&&!hx[d]&&!hy[d])return 0;
   for(int j=i+1;j<4;j++){int e=4*v+j;if((al[e]>>2)==w&&hx[e]==hx[d]&&hy[e]==hy[d])return 0;}}return 1;}
// translation test: phi acts as identity on H1
static int istrans(int*img){int px[M/4],py[M/4],seen[M/4]={0};
  // h(phi(d))-h(d) must be exact
  int st[M/4],sp=0;st[sp++]=0;seen[0]=1;px[0]=py[0]=0;
  while(sp){int v=st[--sp];for(int i=0;i<4;i++){int d=4*v+i,w=al[d]>>2;int dx=hx[img[d]]-hx[d],dy=hy[img[d]]-hy[d];
    if(!seen[w]){seen[w]=1;px[w]=px[v]+dx;py[w]=py[v]+dy;st[sp++]=w;}else if(px[w]!=px[v]+dx||py[w]!=py[v]+dy)return 0;}}
  return 1;}
static void leaf(){
  rooted++;int img[M];static int A[4*M][M];static int As[4*M];int na=0,np=0;
  for(int s=1;s>=-1;s-=2)for(int r=0;r<D;r++){int c=cmpcode(r,s,img);if(c<0)return;if(c==0){memcpy(A[na],img,sizeof img);As[na++]=s;if(s==1)np++;}}
  homology();if(minf>=3&&!simplecover())return;
  int T[4*M],nt=0;for(int i=0;i<na;i++)T[i]=(As[i]==1&&istrans(A[i])),nt+=T[i];
  // orientation-preserving weight: chiral pairs count twice
  double w=(na==np?2.0:1.0)/np;Wall+=w;maps_all++;int prim=(nt==1);if(prim){maps_prim++;Wprim+=w;}
  // smoothings: bit 0 joins (0,1)(2,3); bit 1 joins (1,2)(3,0)
  static unsigned char ok[1<<12];int ns=0;int S=1<<n;
  for(int b=0;b<S;b++){unsigned long long seen=0;ok[b]=1;
    for(int d=0;d<D&&ok[b];d++)if(!(seen>>d&1)){int e=d,sx=0,sy=0;do{int a=al[e];seen|=1ull<<e|1ull<<a;sx+=hx[e];sy+=hy[e];
        int i=a&3,bit=b>>(a>>2)&1;int j=bit?(i==1?2:i==2?1:i==3?0:3):(i^1);e=(a&~3)|j;}while(e!=d);if(!sx&&!sy)ok[b]=0;}
    ns+=ok[b];}
  if(ns){work_all++;if(prim)work_prim++;states_tot+=ns;
    // laces: (smoothing, direction) up to automorphism, no translation keeps it. direction = common homology class sign
    for(int b=0;b<S;b++)if(ok[b])for(int o=0;o<2;o++){
      // orient: direction bit of each dart (1 = outgoing)
      int out_[M];{unsigned long long seen=0;int cx=0,cy=0;for(int d=0;d<D;d++)if(!(seen>>d&1)){int e=d,sx=0,sy=0,L[M],l=0;do{int a=al[e];L[l++]=e;seen|=1ull<<e|1ull<<a;sx+=hx[e];sy+=hy[e];int i=a&3,bit=b>>(a>>2)&1;int j=bit?(i==1?2:i==2?1:i==3?0:3):(i^1);e=(a&~3)|j;}while(e!=d);
          if(!cx&&!cy){cx=sx;cy=sy;if(o){cx=-cx;cy=-cy;}}
          int same=(sx==cx&&sy==cy);if(!same&&!(sx==-cx&&sy==-cy)){fprintf(stderr,"classes differ\n");exit(1);}
          for(int t=0;t<l;t++){out_[L[t]]=same;out_[al[L[t]]]=!same;}}}
      unsigned long long m=0;for(int d=0;d<D;d++)if(out_[d])m|=1ull<<d;
      // orientation + smoothing as key: smoothing is implied by (b), images computed on pairs
      int best=1;for(int i=0;i<na&&best;i++){unsigned long long mi=0;int bi=0;for(int d=0;d<D;d++)if(m>>d&1)mi|=1ull<<A[i][d];
          for(int v=0;v<n;v++){int p=0+4*v,q=(b>>v&1)?4*v+3:4*v+1;int P=A[i][p],Q=A[i][q];int lo=(P&3)<(Q&3)?P&3:Q&3,hi=(P&3)+(Q&3)-lo;int bb=((lo==0&&hi==1)||(lo==2&&hi==3))?0:1;bi|=bb<<(P>>2);}
          if(bi<b||(bi==b&&mi<m))best=0; if(T[i]&&!(i==0)&&bi==b&&mi==m){int id=1;for(int d=0;d<D;d++)if(A[i][d]!=d)id=0;if(!id)best=0;}}
      laces+=best;}
  }
  if(out){fprintf(out,"%d %d %d %d %d ",n,prim,ns,na,np);for(int d=0;d<D;d++)fprintf(out,"%d%c",al[d],d<D-1?',':' ');for(int d=0;d<D;d++)fprintf(out,"%d:%d%c",hx[d],hy[d],d<D-1?',':'\n');}
}
static int same(int a,int b){int c=nx[a];while(c!=a){if(c==b)return 1;c=nx[c];}return 0;}
static void rec(int nv,int gen,int open);
static void glue(int a,int b,int nv,int gen,int open){
  int p=pv[a],x=nx[a],y=pv[b],z=nx[b];int gp=g[p],gy=g[y],ga=g[a],gb=g[b];
  int idx[4]={p,y,x,z};int s1[4],s2[4],s3[4];for(int i=0;i<4;i++){s1[i]=nx[idx[i]];s2[i]=pv[idx[i]];s3[i]=g[idx[i]];}
  int good=1;
  if(x==b&&z==a){if(ga+1<minf||gb+1<minf)good=0;}
  else if(x==a&&z==b){if(ga+gb+2<minf)good=0;}
  else if(x==b){if(ga+1<minf)good=0;nx[p]=z;pv[z]=p;g[p]=gp+1+gb;}
  else if(z==a){if(gb+1<minf)good=0;nx[y]=x;pv[x]=y;g[y]=gy+1+ga;}
  else if(x==a){nx[y]=z;pv[z]=y;g[y]=gy+1+ga+1+gb;}
  else if(z==b){nx[p]=x;pv[x]=p;g[p]=gp+1+gb+1+ga;}
  else{nx[p]=z;pv[z]=p;g[p]=gp+1+gb;nx[y]=x;pv[x]=y;g[y]=gy+1+ga;}
  if(good){al[a]=b;al[b]=a;rec(nv,gen,open);al[a]=al[b]=-1;}
  for(int i=3;i>=0;i--){nx[idx[i]]=s1[i];pv[idx[i]]=s2[i];g[idx[i]]=s3[i];}
}
static void rec(int nv,int gen,int open){
  if(!open){if(nv==n&&gen==1)leaf();return;}
  if(gen==1){unsigned long long seen=0;for(int d=0;d<4*nv;d++)if(al[d]<0&&!(seen>>d&1)){int l=0,c=d;do{seen|=1ull<<c;l++;c=nx[c];}while(c!=d);if(l&1)return;}}
  int a=0;while(al[a]>=0)a++;
  for(int b=a+1;b<4*nv;b++)if(al[b]<0){int s=same(a,b);if(!s&&gen==1)continue;glue(a,b,nv,gen+!s,open-2);}
  if(nv<n){int q=4*nv;for(int i=0;i<4;i++){al[q+i]=-1;nx[q+i]=q+(i+1)%4;pv[q+i]=q+(i+3)%4;g[q+i]=0;}glue(a,q,nv+1,gen,open+2);}
}
int main(int c,char**v){n=atoi(v[1]);minf=atoi(v[2]);out=c>3?fopen(v[3],"w"):0;D=4*n;memset(al,-1,sizeof al);
  for(int i=0;i<4;i++){nx[i]=(i+1)%4;pv[i]=(i+3)%4;g[i]=0;}rec(1,0,4);
  printf("%d %d %lld %lld %lld %lld %lld %lld %.10f %.10f\n",n,minf,rooted,maps_all,maps_prim,work_all,work_prim,laces,Wall,Wprim);if(out)fclose(out);return 0;}
