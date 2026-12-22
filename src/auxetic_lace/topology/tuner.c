// Score of a joint layout: the smooth maximum of Poisson's ratio over pulling directions, plus penalties on narrow angles,
// short struts and joints too near a strut. Lengths are scaled so that the cell holds one joint per unit area.
#include <math.h>
#include <string.h>
#define N 20
#define DD (4*N)
typedef struct{int n,I[2*N],J[2*N];double H[2*N][2];int eid[DD];double sg[DD];int nf,fl[DD],f[DD][DD];double amin,rmin,cl,k,beta,w;}Net;
static int homog(const Net*q,double d[][2],double area,double k,double C[3][3]){
  int n=q->n,m=2*n-2,T=m+3;double K[2*N+3][2*N+3];for(int x=0;x<T;x++)memset(K[x],0,T*sizeof(double));double rot[2*N][2*N+3];
  for(int e=0;e<2*n;e++){double l2=d[e][0]*d[e][0]+d[e][1]*d[e][1],l=sqrt(l2),c=d[e][0]/l,s=d[e][1]/l,a[2*N+3];memset(a,0,sizeof a);memset(rot[e],0,sizeof rot[e]);
    int i=q->I[e]-1,j=q->J[e]-1;if(j>=0){a[2*j]+=c;a[2*j+1]+=s;rot[e][2*j]-=s/l;rot[e][2*j+1]+=c/l;}if(i>=0){a[2*i]-=c;a[2*i+1]-=s;rot[e][2*i]+=s/l;rot[e][2*i+1]-=c/l;}
    a[m]=c*c*l;a[m+1]=s*s*l;a[m+2]=c*s*l;rot[e][m]=-s*c;rot[e][m+1]=s*c;rot[e][m+2]=(c*c-s*s)/2;
    for(int x=0;x<T;x++)if(a[x]!=0)for(int y=0;y<T;y++)K[x][y]+=a[x]*a[y]/l;}
  for(int v=0;v<n;v++)for(int a=0;a<4;a++)for(int b=a+1;b<4;b++){double*r=rot[q->eid[4*v+a]],*t=rot[q->eid[4*v+b]],z[2*N+3];for(int x=0;x<T;x++)z[x]=r[x]-t[x];
    for(int x=0;x<T;x++)if(z[x]!=0)for(int y=0;y<T;y++)K[x][y]+=k/8*z[x]*z[y];}
  for(int p=0;p<m;p++){if(K[p][p]<1e-14)return 1;for(int x=p+1;x<T;x++){double f=K[x][p]/K[p][p];if(f!=0)for(int y=p;y<T;y++)K[x][y]-=f*K[p][y];}}
  for(int x=0;x<3;x++)for(int y=0;y<3;y++)C[x][y]=K[m+x][m+y]/area;return 0;}

// Fused struts of width t (pin spacing 1, E=1, unit depth), bending + shear + stretch; optional necks of width th, length lh at both ends
static double T_=0.08,TH=0,LH=0;void setbeam(double t,double th,double lh){T_=t;TH=th;LH=lh;}
#define Q (3*N+3)
static int homogB(const Net*q,double d[][2],double area,double C[3][3]){int n=q->n,m=3*n,T=m+3;double K[Q][Q];for(int x=0;x<T;x++)memset(K[x],0,T*sizeof(double));double G=1/2.84,kap=5./6;
  for(int e=0;e<2*n;e++){double l=hypot(d[e][0],d[e][1]),c=d[e][0]/l,s=d[e][1]/l,b=l-2*LH;if(b<=0)return 1;int i=q->I[e],j=q->J[e];
    double A=T_,I=T_*T_*T_/12,fa=b/A;double x=b/(3*I),y=-b/(6*I),z=1/(kap*G*A*b);double f1=x+z,f2=y+z; if(LH>0){double r=LH/(TH*TH*TH/12);f1+=r;fa+=2*LH/TH;}
    double D=f1*f1-f2*f2,m1=f1/D,m2=-f2/D;double ax[Q],a[Q],h[Q];memset(ax,0,sizeof ax);memset(a,0,sizeof a);
    ax[3*j]+=c;ax[3*j+1]+=s;ax[3*i]-=c;ax[3*i+1]-=s;ax[m]=c*c*l;ax[m+1]=s*s*l;ax[m+2]=c*s*l;
    double p[Q];memset(p,0,sizeof p);p[3*j]-=s/l;p[3*j+1]+=c/l;p[3*i]+=s/l;p[3*i+1]-=c/l;p[m]=-s*c;p[m+1]=s*c;p[m+2]=(c*c-s*s)/2;
    for(int u=0;u<T;u++){a[u]=-p[u];h[u]=-p[u];}a[3*i+2]+=1;h[3*j+2]+=1;
    for(int u=0;u<T;u++)for(int v=0;v<T;v++)K[u][v]+=ax[u]*ax[v]/fa+m1*(a[u]*a[v]+h[u]*h[v])+m2*(a[u]*h[v]+h[u]*a[v]);}
  for(int p=0;p<m;p++){if(p<2)continue;if(K[p][p]<1e-16)return 1;for(int x=p+1;x<T;x++){double f=K[x][p]/K[p][p];if(f!=0)for(int y=p;y<T;y++)K[x][y]-=f*K[p][y];}}
  for(int x=0;x<3;x++)for(int y=0;y<3;y++)C[x][y]=K[m+x][m+y]/area;return 0;}
static int MODEL=0;void setmodel(int m){MODEL=m;} // 0 = pinned bars with angle springs, 1 = fused struts
static int stiffness(const Net*q,double d[][2],double area,double k,double C[3][3]){return MODEL?homogB(q,d,area,C):homog(q,d,area,k,C);}
static int inv3(double A[3][3],double B[3][3]){double D=A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1])-A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0])+A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]);if(!(fabs(D)>1e-300))return 1;
  for(int i=0;i<3;i++)for(int j=0;j<3;j++){int a=(j+1)%3,b=(j+2)%3,c=(i+1)%3,d=(i+2)%3;B[i][j]=(A[a][c]*A[b][d]-A[a][d]*A[b][c])/D;}return 0;}
static int geom(const Net*q,const double*x,double d[][2]){int n=q->n;const double*L=x+2*n;double det=L[0]*L[3]-L[1]*L[2];if(det<=1e-9)return 1;double s=sqrt(n/det);
  for(int e=0;e<2*n;e++)for(int c=0;c<2;c++)d[e][c]=s*(x[2*q->J[e]+c]-x[2*q->I[e]+c]+q->H[e][0]*L[c]+q->H[e][1]*L[2+c]);return 0;}
// out: worst nu, best nu, smallest angle, bar ratio, clearance
static double pen(const Net*q,double d[][2],double*out){int n=q->n;double P=0,am=9,lm=1e9,lM=0,cm=1e9;double l[2*N];
  for(int e=0;e<2*n;e++){l[e]=hypot(d[e][0],d[e][1]);if(l[e]<lm)lm=l[e];if(l[e]>lM)lM=l[e];}
  for(int v=0;v<n;v++)for(int i=0;i<4;i++){int a=4*v+i,b=4*v+(i+1)%4;double*A=d[q->eid[a]],*B=d[q->eid[b]],s=q->sg[a]*q->sg[b];double t=atan2(s*(A[0]*B[1]-A[1]*B[0]),s*(A[0]*B[0]+A[1]*B[1]));if(t<-1.5)t+=2*M_PI;if(t<am)am=t;double u=q->amin-t;if(u>0)P+=u*u;}
  for(int e=0;e<2*n;e++){double u=q->rmin-l[e]/lM;if(u>0)P+=u*u;}
  for(int f=0;f<q->nf;f++){int m=q->fl[f];double X[DD+1][2];X[0][0]=X[0][1]=0;for(int i=0;i<m;i++)for(int c=0;c<2;c++)X[i+1][c]=X[i][c]+q->sg[q->f[f][i]]*d[q->eid[q->f[f][i]]][c];
    for(int i=0;i<m;i++)for(int j=0;j<m;j++){if(j==i||(j+1)%m==i)continue;double ux=X[j+1][0]-X[j][0],uy=X[j+1][1]-X[j][1],wx=X[i][0]-X[j][0],wy=X[i][1]-X[j][1];double t=(ux*wx+uy*wy)/(ux*ux+uy*uy);t=t<0?0:t>1?1:t;double r=hypot(wx-t*ux,wy-t*uy);if(r<cm)cm=r;double u=q->cl-r;if(u>0)P+=u*u;}}
  if(out){out[2]=am;out[3]=lm/lM;out[4]=cm;}return P;}
static void nurange(double S[3][3],int M,double beta,double*mx,double*mn,double*sm){double v[400];*mx=-1e9;*mn=1e9;
  for(int t=0;t<M;t++){double th=M_PI*t/M,c=cos(th),s=sin(th),a[3]={c*c,s*s,c*s},b[3]={s*s,c*c,-c*s},p=0,r=0;for(int i=0;i<3;i++)for(int j=0;j<3;j++){p+=a[i]*S[i][j]*b[j];r+=a[i]*S[i][j]*a[j];}v[t]=-p/r;if(v[t]>*mx)*mx=v[t];if(v[t]<*mn)*mn=v[t];}
  double z=0;for(int t=0;t<M;t++)z+=exp(beta*(v[t]-*mx));*sm=*mx+log(z/M)/beta;}
double score(const Net*q,const double*x){double d[2*N][2],C[3][3],S[3][3],a,b,s;if(geom(q,x,d))return 1e3;double P=pen(q,d,0);if(stiffness(q,d,q->n,q->k,C)||inv3(C,S))return 1e3;nurange(S,24,q->beta,&a,&b,&s);return s+q->w*P;}
double grad(const Net*q,double*x,double*g){int m=2*q->n+4;for(int i=0;i<m;i++){double h=1e-6,o=x[i];x[i]=o+h;double a=score(q,x);x[i]=o-h;double b=score(q,x);x[i]=o;g[i]=(a-b)/(2*h);}return score(q,x);}
int report(const Net*q,const double*x,double k,double*out,double*Cout){double d[2*N][2],C[3][3],S[3][3],s;if(geom(q,x,d))return 1;pen(q,d,out);if(stiffness(q,d,q->n,k,C)||inv3(C,S))return 2;nurange(S,360,50,out,out+1,&s);memcpy(Cout,C,sizeof C);return 0;}
