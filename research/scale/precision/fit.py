"""One fit over a whole camera shot, both fighters, true camera, canvas, fixed bodies. CPU."""
from body import *
import time
BODY=list(range(21))+[41,62,30,51]            # 21 body points, wrists, fists
SOLE=[[15,16,17],[18,19,20]]
CAPS=[((9,10),(5,6),.15),((3,4),(3,4),.11),(5,7,.055),(6,8,.055),(7,62,.045),(8,41,.045),(51,51,.065),(30,30,.065),(9,11,.08),(10,12,.08),(11,13,.055),(12,14,.055)]
T32=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32)
def rv(v):
    th=torch.linalg.norm(v+1e-12,dim=-1,keepdim=True).clamp_min(1e-7);k=v/th;z=torch.zeros_like(k[...,0])
    K=torch.stack([torch.stack([z,-k[...,2],k[...,1]],-1),torch.stack([k[...,2],z,-k[...,0]],-1),torch.stack([-k[...,1],k[...,0],z],-1)],-2)
    s,c=torch.sin(th)[...,None],torch.cos(th)[...,None];return torch.eye(3)+s*K+(1-c)*K@K
gm=lambda e2,s2:s2*e2/(e2+s2)                 # Geman-McClure in units of e2
def pt(k,a): return k[:,list(a)].mean(1) if isinstance(a,tuple) else k[:,a]
def segd(a0,a1,b0,b1):
    d1,d2,r=a1-a0,b1-b0,a0-b0;a=(d1*d1).sum(-1).clamp_min(1e-9);e=(d2*d2).sum(-1).clamp_min(1e-9);f=(d2*r).sum(-1);c=(d1*r).sum(-1);b=(d1*d2).sum(-1)
    s=((b*f-c*e)/(a*e-b*b).clamp_min(1e-9)).clamp(0,1);t=(b*s+f)/e
    s=torch.where(t<0,(-c/a).clamp(0,1),torch.where(t>1,((b-c)/a).clamp(0,1),s));t=t.clamp(0,1);return ((a0+d1*s[...,None])-(b0+d2*t[...,None])).norm(dim=-1)
class Person:
    def __init__(s,h,r,frames,obs,height,camf,lens_from=None,rayfix=True,body=None):
        """r: SAM arrays on `frames`; obs (N,17,3) px+weight; camf(f)->R,F,C"""
        from floor import rayrot
        s.fr=list(frames);N=s.N=len(frames);s.r=r
        cs=[camf(f) for f in frames];s.Rw=T32([c[0] for c in cs]);s.F=T32([c[1] for c in cs])[:,None];s.C=T32(cs[0][2]);s.obs=T32(obs)
        kc=r["kp3d"]+r["cam_t"][:,None];F0=np.ravel(r["focal"]).astype(float);pel=kc[:,[9,10]].mean(1)
        s.uvp=np.stack([W/2+F0*pel[:,0]/pel[:,2],H/2+F0*pel[:,1]/pel[:,2]],1)
        G=np.array([rayrot(s.uvp[i],F0[i],cs[i][1]) if rayfix else np.eye(3) for i in range(N)])
        R0=roma.euler_to_rotmat("ZYX",T32(r["global_rot"])).numpy()
        s.R0=T32(np.einsum("nji,njk,k,nkl->nil",np.array([c[0] for c in cs]),G,np.array([1.,-1,-1]),R0))
        s.pose0=T32(r["body_pose"]);s.hand=T32(r["hand_pose"])
        shp=T32(np.median(r["shape"],0));s.sc0=T32(np.median(r["scale"],0))[None]
        if body is not None: shp,s.sc0,s.k=body
        s.b=Body(h,shp);s.shp=shp
        if body is None:
            z=torch.zeros(1,3);v=full_verts(h,z,torch.zeros(1,133),s.hand[:1]*0,s.sc0,shp[None])[0];s.k=height/float(v[:,1].max()-v[:,1].min())
        with torch.no_grad(): s.loc0=s.b.kp(s.R0,s.pose0,s.hand,s.sc0.expand(N,-1))[0][:,:70]*s.k
        l=s.loc0.numpy();pe=l[:,[9,10]].mean(1);low=l[:,15:21,1].min(1)
        T0=[]
        for i,f in enumerate(frames):
            Rm,F,c=cs[i];d=np.r_[(s.uvp[i]-[W/2,H/2])/F,1]@Rm;y=pe[i,1]-low[i];P=c+d*(y-c[1])/d[1];T0.append(P-pe[i])
        T0=np.array(T0);from scipy.ndimage import median_filter;from scipy.signal import savgol_filter
        cut=[0]+[i for i in range(1,N) if frames[i]-frames[i-1]>3]+[N]
        for u,v in zip(cut,cut[1:]):
            n=v-u;wl=min(15,n-(1-n%2))
            if wl>=5: T0[u:v]=savgol_filter(median_filter(T0[u:v],(min(9,wl),1),mode='nearest'),wl,2,axis=0)
        s.T0=T32(T0);s.dr=torch.zeros(N,3,requires_grad=True);s.dp=torch.zeros(N,133,requires_grad=True);s.T=s.T0.clone().requires_grad_(True);s.ds=torch.zeros(1,28,requires_grad=True)
        s.valid=torch.ones(N)
        X2=kc[:,BODY];s.obs2=T32(np.stack([W/2+F0[:,None]*X2[...,0]/X2[...,2],H/2+F0[:,None]*X2[...,1]/X2[...,2]],-1))
    def fwd(s):
        k=s.b.kp(rv(s.dr)@s.R0,s.pose0+s.dp,s.hand,(s.sc0+s.ds).expand(s.N,-1))[0][:,:70]*s.k;return k,k+s.T[:,None]
    def proj(s,X):
        q=torch.einsum("nij,nkj->nki",s.Rw,X-s.C);return torch.stack([W/2+s.F*q[...,0]/q[...,2],H/2+s.F*q[...,1]/q[...,2]],-1),q
CW=T32([.6,.4,.4,.5,.5,1,1,1,1,1,1,.15,.15,1,1,1,1])
DEF=dict(hip=1.,d2w=1.,sam2d=0.,awr=80.,s2d=.02,lat=.05,dep=.10,p3=.1,pose=.02,acc=1.,floor=1.,still=1.,pen=1.,rope=1.,scale=1.)
def fit(P,fps=60.,iters=220,lr=.02,w=None,log=True):
    w={**DEF,**(w or {})};pr=[x for p in P for x in(p.dr,p.dp,p.T)];sc=[p.ds for p in P]
    opt=torch.optim.Adam([dict(params=pr,lr=lr),dict(params=sc,lr=lr*.3 if w["scale"] else 0.)])
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min(1,(i+5)/15)*(1 if i<iters*.6 else .1+.9*(1-(i-iters*.6)/(iters*.4))))
    aS=torch.full((len(BODY),),25.);aS[21:]=w['awr'];aS[[7,8]]=50.;aS[[9,10]]=12.
    t0=time.time();pair=None
    if len(P)==2:
        a={f:i for i,f in enumerate(P[0].fr)};b={f:i for i,f in enumerate(P[1].fr)};c=sorted(set(a)&set(b));pair=(torch.tensor([a[f] for f in c]),torch.tensor([b[f] for f in c]))
    for it in range(iters):
        opt.zero_grad();tot=0;parts={};Xs=[]
        for p in P:
            loc,X=p.fwd();Xs.append(X);uv,q=p.proj(X[:,COCO])
            mpp=q[...,2]/p.F                                    # metres per pixel
            e2=((uv-p.obs[...,:2])*mpp.detach()[...,None]).pow(2).sum(-1)/w["s2d"]**2
            hw=CW.clone();hw[[11,12]]*=w["hip"];L=dict(d2=w["d2w"]*(gm(e2,16.)*p.obs[...,2]*hw).sum())
            if w["sam2d"]:
                u2,q2=p.proj(X[:,BODY]);e3=((u2-p.obs2)*(q2[...,2]/p.F).detach()[...,None]).pow(2).sum(-1)/.03**2;L["s2"]=w["sam2d"]*(gm(e3,9.)*p.valid[:,None]).sum()
            d=torch.einsum("nij,nkj->nki",p.Rw,(loc-loc[:,[9,10]].mean(1,keepdim=True)-(p.loc0-p.loc0[:,[9,10]].mean(1,keepdim=True)))[:,BODY])
            L["p3"]=w["p3"]*(gm((d[...,:2].pow(2).sum(-1)/w["lat"]**2+d[...,2].pow(2)/w["dep"]**2),9.).sum(1)*p.valid).sum()
            L["pose"]=w["pose"]*((p.dp/.1).pow(2).sum()+(p.dr/.1).pow(2).sum())
            Y=X[:,BODY];dtok=T32(np.diff(p.fr)==1);m=(dtok[1:]*dtok[:-1])[:,None]
            ac=(Y[2:]-2*Y[1:-1]+Y[:-2])*fps*fps;L["acc"]=w["acc"]*(gm((ac/aS[None,:,None]).pow(2).sum(-1),9.)*m).sum()*.5
            dp=(p.dp[1:]-p.dp[:-1])*dtok[:,None];L["pv"]=(dp/.05).pow(2).sum()*.02
            so=X[:,15:21,1];lo=torch.stack([so[:,:3].amin(1),so[:,3:].amin(1)],1)
            L["floor"]=w["floor"]*((torch.relu(-so)/.01).pow(2).sum()+gm((lo.amin(1)/.015).pow(2),9.).sum())
            v=(X[1:,15:21]-X[:-1,15:21])[...,[0,2]]*fps;L["still"]=w["still"]*(gm((v/.15).pow(2).sum(-1),4.)*dtok[:,None]).sum()*.5
            L["rope"]=w["rope"]*(torch.relu(X[:,BODY][...,[0,2]].abs()-3.15)/.05).pow(2).sum()*.2
            L["scale"]=(p.ds/.15).pow(2).sum()*20
            for k,z in L.items(): parts[k]=parts.get(k,0)+float(z.detach());tot=tot+z
        if pair is not None and w["pen"]:
            A=Xs[0][pair[0]],Xs[1][pair[1]];ca=[(torch.stack([pt(k,c[0]) for c in CAPS],1),torch.stack([pt(k,c[1]) for c in CAPS],1)) for k in A];rad=T32([c[2] for c in CAPS])
            D=segd(ca[0][0][:,:,None],ca[0][1][:,:,None],ca[1][0][:,None],ca[1][1][:,None]);z=w["pen"]*(torch.relu(rad[:,None]+rad[None]-D)/.015).pow(2).sum();parts["pen"]=float(z.detach());tot=tot+z
        tot.backward();opt.step();sch.step()
        if log and it%60==0 or it==iters-1 and log: print("  it",it,{k:round(v) for k,v in parts.items()},"%.0fs"%(time.time()-t0),flush=True)
    with torch.no_grad(): return [p.fwd()[1].numpy() for p in P]
def overlap(Xa,fa,Xb,fb):
    a={f:i for i,f in enumerate(fa)};b={f:i for i,f in enumerate(fb)};c=[f for f in fa if f in b];A=T32(Xa[[a[f] for f in c]]),T32(Xb[[b[f] for f in c]])
    ca=[(torch.stack([pt(k,q[0]) for q in CAPS],1),torch.stack([pt(k,q[1]) for q in CAPS],1)) for k in A];rad=T32([q[2] for q in CAPS])
    D=(rad[:,None]+rad[None]-segd(ca[0][0][:,:,None],ca[0][1][:,:,None],ca[1][0][:,None],ca[1][1][:,None])).amax((1,2)).numpy();return (D>.02).mean(),max(0,D.max()),c,D
def obs_for(t,frames):
    from floor import kpd
    K,_=kpd(t);o=np.array([K.get(f,np.zeros((17,3))) for f in frames],float);c=np.clip(o[...,2],0,1);o[...,2]=np.where(c>.35,c**2,0);o[...,2]*=(o[...,1]<1068)&(o[...,0]>5)&(o[...,0]<W-5);return o
def metrics(X,p,name,obs=None,fps=60.):
    obs=p.obs.numpy() if obs is None else obs
    uv,q=p.proj(T32(X[:,COCO]));uv=uv.numpy();mpp=(q[...,2]/p.F).numpy();ok=obs[...,2]>.25;e=np.linalg.norm(uv-obs[...,:2],axis=-1);cm=e*mpp*100;use=[0,3,4,5,6,7,8,9,10,13,14,15,16]
    e=np.where(ok,e,np.nan);cm=np.where(ok,cm,np.nan);so=X[:,15:21];lo=np.stack([so[:,:3,1].min(1),so[:,3:,1].min(1)],1)
    dt=np.diff(p.fr)==1;v=np.stack([np.linalg.norm(np.diff(X[:,j].mean(1),axis=0)[:,[0,2]],axis=1)*fps for j in SOLE],1);st=np.minimum(v[:,0],v[:,1])[dt]
    ac=np.linalg.norm((X[2:]-2*X[1:-1]+X[:-2])*fps*fps,axis=-1)
    print(f"{name:26s} video med {np.nanmedian(e[:,use]):5.1f} px = {np.nanmedian(cm[:,use]):4.1f} cm (p90 {np.nanpercentile(cm[:,use],90):4.1f}) wrists {np.nanmedian(cm[:,[9,10]]):4.1f} cm | lowest sole med {np.median(lo.min(1))*100:5.1f} cm, below -1cm {(lo.min(1)<-.01).mean():4.0%} | slower foot {np.median(st):.2f} m/s | wrist acc med {np.median(ac[:,[41,62]]):.0f} pelvis {np.median(ac[:,[9,10]]):.0f}",flush=True)
    return cm
