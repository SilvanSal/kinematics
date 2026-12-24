"""How well can the body be known from ONE camera at 40 m? Linearised posterior (Cramer-Rao type) on real motion."""
from fit import *
torch.set_num_threads(6)
FXx={d["t"]:d for d in pickle.load(open("fit_full.pkl","rb"))};h=Head();N=21
G={"pelvis":[9,10],"head":[0,3,4],"shoulder":[5,6],"elbow":[7,8],"wrist":[62,41],"knee":[11,12],"foot":[15,17,18,20]}
BI={b:i for i,b in enumerate(BODY)}
def jac(t,st,step):
    d=FXx[t];ix=[st+i*step for i in range(N)];b=Body(h,T32(d["shp"]));Rm=rv(T32(d["dr"][ix]))@T32(d["R0"][ix]);po=T32(d["pose0"][ix]+d["dp"][ix]);ha=T32(d["hand"][ix]);sc=T32(d["sc0"]+d["ds"]).expand(N,-1)
    q=torch.zeros(N,133,requires_grad=True)
    X=b.kp(rv(q[:,:3])@Rm,po+torch.cat([q[:,3:],torch.zeros(N,3)],1),ha,sc)[0][:,BODY]*d["k"]
    J=torch.zeros(N,len(BODY),3,133)
    for k in range(len(BODY)):
        for a in range(3): J[:,k,a]=torch.autograd.grad(X[:,k,a].sum(),q,retain_graph=True)[0]
    J=torch.cat([J,torch.eye(3).expand(N,len(BODY),3,3)],-1)       # + translation
    Rw=T32([cam(d["fr"][i])[0] for i in ix]);return torch.einsum("nab,nkbd->nkad",Rw,J).double(),X.detach(),Rw,ix   # camera axes: right, down, depth
def post(J,Rw,X,fps,s2=.02,floor=True,sam=0,acc=(10.,40.,150.),drop=(),bone=True):
    P=J.shape[-1];D=N*P;A=torch.zeros(D,D,dtype=torch.float64);pr=torch.full((P,),1/.5**2,dtype=torch.float64);pr[:3]=1/.5**2;pr[-3:]=1/1.**2
    for n in range(N): i=slice(n*P,n*P+P);A[i,i]+=torch.diag(pr)
    w2=torch.ones(len(BODY),dtype=torch.float64)
    for b in drop: w2[BI[b]]=0
    for n in range(N):
        i=slice(n*P,n*P+P);Jp=(J[n,:,:2]*w2[:,None,None]**.5).reshape(-1,P);A[i,i]+=Jp.T@Jp/s2**2
        if floor:
            up=Rw[n].double()[:,1];so=X[n,15:21,1]
            for j in (range(0,3),range(3,6)):
                k=min(j,key=lambda q:so[q]);Jy=up@J[n,15+k];
                if so[k]<so.min()+.03: A[i,i]+=torch.outer(Jy,Jy)/.015**2
    if sam:                                   # body-relative 3D guess, error constant over the window (worst case)
        Jr=(J-J[:,[9,10]].mean(1,keepdim=True))[:,:,2].permute(0,1,2)     # depth part
        M=Jr.permute(1,0,2).reshape(len(BODY),D)/N;A+=M.T@M/sam**2
    a=torch.full((len(BODY),),acc[1],dtype=torch.float64);a[[9,10]]=acc[0];a[21:]=acc[2];a[7:9]=acc[2]/2
    for n in range(1,N-1):
        i=slice((n-1)*P,(n+2)*P);Ja=torch.cat([J[n-1],-2*J[n],J[n+1]],-1)*fps**2/a[:,None,None];Ja=Ja.reshape(-1,3*P);A[i,i]+=Ja.T@Ja/3
        # planted foot does not move
        if floor:
            so=X[n,15:21,1];k=int(so.argmin());Jv=torch.cat([J[n-1,15+k],-J[n,15+k]],-1)*fps/.05;i2=slice((n-1)*P,(n+1)*P);A[i2,i2]+=Jv.T@Jv
    m=N//2;cols=torch.zeros(D,len(BODY)*3,dtype=torch.float64);cols[m*P:m*P+P]=J[m].reshape(-1,P).T
    rel=torch.zeros_like(cols);rel[m*P:m*P+P]=(J[m]-J[m,[9,10]].mean(0,keepdim=True)).reshape(-1,P).T
    L=torch.linalg.cholesky(A);f=lambda c:(torch.linalg.solve_triangular(L,c,upper=False)**2).sum(0).reshape(-1,3).sqrt()*100
    return f(cols),f(rel)
SC=[("60/s, 2D 2 cm, no floor",dict(floor=False)),("+ canvas and planted foot",{}),("+ SAM depth guess 10 cm",dict(sam=.10)),("+ SAM guess 5 cm",dict(sam=.05)),("2D 1 cm + canvas + SAM 10 cm",dict(sam=.10,s2=.01)),("2D 0.5 cm + canvas + SAM 5 cm",dict(sam=.05,s2=.005)),("2D 2 cm, wrists hidden",dict(sam=.10,drop=(62,41,51,30)))]
R_={};cases=[(10,60),(10,190),(10,215),(10,330),(9,60),(9,190),(9,215),(9,330)]
JJ=[jac(t,s,1) for t,s in cases];JJ2=[jac(t,s,2) for t,s in cases]
for n,k in SC+[("30/s, 2D 2 cm + canvas + SAM 10 cm",dict(sam=.10,half=1))]:
    k=dict(k);hf=k.pop("half",0);o=[post(J,Rw,X,30. if hf else 60.,**k) for J,X,Rw,_ in (JJ2 if hf else JJ)]
    ab=torch.stack([x[0] for x in o]).mean(0);re=torch.stack([x[1] for x in o]).mean(0)
    print(f"{n:36s}"+" | ".join(f"{g} side/up {ab[[BI[b] for b in B_]][:,:2].mean():.1f} depth {ab[[BI[b] for b in B_]][:,2].mean():.1f} (rel. pelvis {re[[BI[b] for b in B_]][:,2].mean():.1f})" for g,B_ in G.items()),flush=True)
