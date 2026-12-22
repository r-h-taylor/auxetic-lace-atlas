// Reduce nets to their primitive cell and print the least dart code, so that equal topologies give equal lines.
// Reads lines 'n al[0],al[1],...' (up to 20 joints), writes the same format; '0 ...' marks input that is no torus net.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define M 80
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
static int hx[M],hy[M];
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

static void canonprint(){ // minimal code of current al
  static int best[M];int img[M];int cur[M];memcpy(best,al,sizeof best);
  for(int s=1;s>=-1;s-=2)for(int r=0;r<D;r++){int ent[M/4],lab[M/4];memset(lab,-1,sizeof lab);int c=0;ent[c]=r;lab[r>>2]=c++;int ok=1;
    for(int k=0;k<D;k++){int d=step(ent[k>>2],k&3,s);int a=al[d],w=a>>2;if(lab[w]<0){lab[w]=c;ent[c++]=a;}cur[k]=4*lab[w]+((s*((a&3)-(ent[lab[w]]&3)))&3);}
    if(memcmp(cur,best,D*sizeof(int))!=0){int k=0;while(cur[k]==best[k])k++;if(cur[k]<best[k])memcpy(best,cur,sizeof best);}}
  printf("%d ",n);for(int d=0;d<D;d++)printf("%d%c",best[d],d<D-1?',':'\n');(void)img;}
static int conn(){int sn[M/4]={0},st[M/4],sp=0,c=1;st[sp++]=0;sn[0]=1;while(sp){int v=st[--sp];for(int i=0;i<4;i++){int w=al[4*v+i]>>2;if(!sn[w]){sn[w]=1;c++;st[sp++]=w;}}}return c==n;}
int main(){char ln[4096];while(fgets(ln,sizeof ln,stdin)){char*p=ln;n=strtol(p,&p,10);D=4*n;for(int d=0;d<D;d++){al[d]=strtol(p,&p,10);if(*p==',')p++;}
  if(!conn()){printf("0 disconnected\n");continue;}
  int F=0;{char sn[M]={0};for(int d=0;d<D;d++)if(!sn[d]){F++;int e=d;do{sn[e]=1;e=step(al[e],1,1);}while(e!=d);}}
  if(F!=n){printf("0 genus F=%d n=%d\n",F,n);continue;}
   homology();
  // quotient by translations
  int mn[M];for(int d=0;d<D;d++)mn[d]=d;
  for(int r=0;r<D;r++){int img[M],lab[M/4],ent[M/4];/* automorphism sending dart 0 to r */int ph[M];memset(ph,-1,sizeof ph);int st[M],sp=0,ok=1;
    for(int i=0;i<4;i++)ph[i]=step(r,i,1);st[sp++]=0;while(sp&&ok){int v=st[--sp];for(int i=0;i<4&&ok;i++){int d=4*v+i,a=al[d],b=al[ph[d]];if(ph[a]<0){for(int j=0;j<4;j++)ph[step(a,j,1)]=step(b,j,1);st[sp++]=a>>2;}else if(ph[a]!=b)ok=0;}}
    if(ok&&istrans(ph))for(int d=0;d<D;d++)if(ph[d]<mn[d])mn[d]=ph[d];}
  int idx[M/4],c=0;memset(idx,-1,sizeof idx);for(int v=0;v<n;v++)if((mn[4*v]>>2)==v)idx[v]=c++;
  if(c<n){int na[M];for(int v=0;v<n;v++)if(idx[v]>=0)for(int i=0;i<4;i++){int t=mn[al[4*v+i]];na[4*idx[v]+i]=4*idx[t>>2]+(t&3);}
    n=c;D=4*n;memcpy(al,na,sizeof na);}
  canonprint();}
 return 0;}
