"""Second-order fit of one camera shot, both fighters, all frames at once, in ring coordinates (metres, y up, canvas y=0).
Every loss term is a robust least-squares term on the 25 body points, so gradient and Gauss-Newton matrix are exact and need no autograd:
  term -> (loss, gradient, 3x3 weights) in POINT space  ->  J^T . J with the analytic body Jacobian  ->  arrow solve  ->  LM accept test."""
import torch,numpy as np,time,roma
from body import Body,rv,euler_jac,BODY
from solve import arrow
from assoc import associate
COCO=[0,1,2,3,4,5,6,7,8,22,21,9,10,11,12,13,14]                         # YOLO/COCO 17 -> position in BODY
CAPS=[((9,10),(5,6),.15),((3,4),(3,4),.11),(5,7,.055),(6,8,.055),(7,22,.045),(8,21,.045),(24,24,.065),(23,23,.065),(9,11,.08),(10,12,.08),(11,13,.055),(12,14,.055)]
W0=dict(speed=1.,cpose=0.,rot=.02,d2w=1.,hip=1.,sam2d=0.,s2s=.03,c2s=9.,s2d=.02,lat=.05,dep=.10,p3=.1,pose=.02,acc=1.,awr=80.,floor=1.,still=1.,pen=1.,rope=1.,scale=1.,pv=.02,c2=16.,c3=9.,ca=9.,cs=4.,cf=9.)
class Camera:
    """per frame: f (T) or (T,2) pixels, R (T,3,3) ring->camera (x right, y down, z forward), C (3) or (T,3) ring position, c principal point"""
    def __init__(s,f,R,C,c,dev,dt):
        T=lambda a:torch.as_tensor(np.asarray(a),device=dev,dtype=dt); s.f=T(f); s.f=s.f[:,None].expand(-1,2) if s.f.dim()==1 else s.f; s.R=T(R); s.C=T(C).expand(len(s.f),3); s.c=T(c)
    @staticmethod
    def from_P(P,dev,dt):
        """3x4 matrices u ~ P [X;1] -> Camera"""
        import cv2; q=[cv2.decomposeProjectionMatrix(np.asarray(p,float))[:3] for p in P]; K=np.array([a[0]/a[0][2,2] for a in q]); return Camera(K[:,[0,1],[0,1]],np.array([a[1] for a in q]),np.array([a[2][:3,0]/a[2][3,0] for a in q]),K[0,:2,2],dev,dt)
class ShotFit:
    """T frames, 2 (or 1) fighters.  data per fighter a (all arrays on the common frame grid, missing frames: weight 0, start values interpolated):
      R0 (T,3,3) body rotation in the ring frame, pose0 (T,133), hand (T,108), T0 (T,3) translation, kp (T,17,3) pixel + weight, valid (T) weight of the 3D prior
      loc0 (T,25,3) optional network 3D points relative to the pelvis, ring axes; shape (45), scale (28), height (m)"""
    def __init__(s,data,cam,fps,mhr,H,dev="cuda",dt=torch.float32,w=None):
        s.w={**W0,**(w or {})}; s.dev,s.dt=dev,dt; T=lambda a:torch.as_tensor(np.asarray(a),device=dev,dtype=dt); s.A=len(data); s.T=len(data[0]["T0"]); s.fps=fps; s.cam=cam
        s.b=Body(mhr,H,torch.as_tensor(np.stack([d["shape"] for d in data])),torch.as_tensor(np.stack([d["scale"] for d in data])),[d["height"] for d in data] if data[0].get("height") else None,dev,dt); b=s.b
        S=lambda k:torch.stack([T(d[k]) for d in data],1).flatten(0,1)             # frame-major: (T*A, ...)
        s.R0,s.pose0,s.hand,s.kp=S("R0"),S("pose0"),S("hand"),S("kp"); s.hand=b.hand_params(s.hand); s.val=S("valid"); s.fid=torch.arange(s.A,device=dev).repeat(s.T); s.fr=torch.arange(s.T,device=dev).repeat_interleave(s.A)
        s.nd=3+b.np; s.p1=s.nd+3; s.p=s.p1*s.A; s.nb=28*s.A; s.x=torch.zeros(s.T*s.A,s.p1,device=dev,dtype=dt); s.x[:,-3:]=S("T0"); s.sc=torch.zeros(s.A,28,device=dev,dtype=dt)
        s.Rc,s.f,s.Cc=cam.R[s.fr],cam.f[s.fr],cam.C[s.fr]; s.K=len(BODY); K=s.K
        X=b.points(b.params(s.R0,s.pose0,s.hand,b.sc0[s.fid]),s.fid); s.loc0=S("loc0") if "loc0" in data[0] else X-X[:,[9,10]].mean(1,keepdim=True)
        pr=data[0].get("prior"); s.pw=.01/T(pr[0])**2 if pr is not None else torch.ones(s.nd-3,device=dev,dtype=dt); s.mu=T(pr[1]) if pr is not None else torch.zeros(s.nd-3,device=dev,dtype=dt)      # measured error of the network per joint angle: size and mean
        s.free=torch.ones(s.T*s.A,s.nd-3,device=dev,dtype=dt); s.trust=torch.ones(len(o_:=s.kp),s.K,device=dev,dtype=dt); vm=torch.full((K,),6.,device=dev,dtype=dt); vm[21:]=14.; vm[[7,8]]=10.; vm[11:21]=8.; s.vm=vm       # fastest believable speed per point, m/s
        s.kp0=s.kp.clone(); s.extra=[d.get("cand") for d in data]; s.states=None; s.hard=[]
        o=(s.kp[...,:2]-cam.c)/s.f[:,None]; s.ray=torch.zeros(len(o),17,2,3,device=dev,dtype=dt); s.ray[...,0,0]=1; s.ray[...,1,1]=1; s.ray[...,2]=-o; s.ray=s.ray@s.Rc[:,None]     # residual (2) = ray (X-C): metres beside the viewing ray
        s.uv3=None
        if "uv3" in data[0]:
            s.uv3=S("uv3"); o=(s.uv3-cam.c)/s.f[:,None]; q=torch.zeros(len(o),K,2,3,device=dev,dtype=dt); q[...,0,0]=1; q[...,1,1]=1; q[...,2]=-o; s.ray3=q@s.Rc[:,None]
        elif s.w['sam2d']: raise ValueError('sam2d needs uv3')
        cw=T([.6,.4,.4,.5,.5,1,1,1,1,1,1,.15*s.w['hip'],.15*s.w['hip'],1,1,1,1])*s.w['d2w']; s.cw=cw; s.w2=s.kp[...,2]*cw; s.Cp=torch.eye(K,device=dev,dtype=dt); s.Cp[:,9]-=.5; s.Cp[:,10]-=.5
        a_=torch.full((K,),25.,device=dev,dtype=dt); a_[21:]=s.w["awr"]; a_[[7,8]]=50.; a_[[9,10]]=12.; s.ia=fps*fps/a_
        cap=torch.zeros(len(CAPS),2,K,device=dev,dtype=dt)
        for i,(u,v,_) in enumerate(CAPS):
            for e,q in enumerate((u,v)): cap[i,e,list(q) if isinstance(q,tuple) else [q]]=1/(len(q) if isinstance(q,tuple) else 1)
        s.cap=cap; s.rad=T([c[2] for c in CAPS]); s.D3=T([1/s.w["lat"]]*2+[1/s.w["dep"]])
        s.M3=torch.einsum("nji,j,njk->nik",s.Rc,s.D3**2,s.Rc); s.gnc=1.
    # ---------------------------------------------------------------- which detection belongs to which limb; facts confirmed by a person
    def _rays(s,uv):
        o=(uv-s.cam.c)/s.f[:,None]; q=torch.zeros(*o.shape[:2],2,3,device=s.dev,dtype=s.dt); q[...,0,0]=1; q[...,1,1]=1; q[...,2]=-o; return q@s.Rc[:,None]
    def reassociate(s,ref=None):
        """ref: (T*A,17,2) pixels; None -> where the present body is"""
        if ref is None: q=(s.points(s.x,s.sc)[:,COCO]-s.Cc[:,None])@s.Rc.mT; ref=s.cam.c+s.f[:,None]*q[...,:2]/q[...,2:]; mpp=q[...,2].mean(1)/s.f[:,0]
        else: mpp=(s.x[:,-3:]-s.Cc).norm(dim=-1)/s.f[:,0]
        n=lambda v:v.view(s.T,s.A,*v.shape[1:]).cpu().numpy().astype(float); K,Rf,M=n(s.kp0),n(ref),n(mpp); o=[associate(K[:,a],Rf[:,a],M[:,a],s.fps,s.extra[a]) for a in range(s.A)]
        s.kp=torch.as_tensor(np.stack([q[0] for q in o],1),device=s.dev,dtype=s.dt).flatten(0,1); s.states=[q[1] for q in o]; s.ray=s._rays(s.kp[...,:2]); s.w2=s.kp[...,2]*s.cw
    def pin(s,t,a,pt,uv,sigma=.02,only=True):
        """confirmed: point pt (BODY number) of fighter a is seen at pixel uv in frame t; quadratic, never down-weighted.  only: the detector's own claim for that limb is dropped"""
        i=t*s.A+a; r=s._rays(torch.as_tensor(uv,device=s.dev,dtype=s.dt)[None,None].expand(len(s.x),1,2).clone())[i,0]/sigma
        for k in (0,1): row=torch.zeros(s.A,s.K,3,device=s.dev,dtype=s.dt); row[a,pt]=r[k]; s.hard.append(("lin",t,row.flatten(),float(r[k]@s.cam.C[t])))
    def distrust(s,t0,t1,a,pts,keep=0.):
        """frames t0..t1: network and detector are wrong for these BODY points of fighter a (confirmed); motion, body model and facts carry them"""
        i=torch.arange(t0,t1+1,device=s.dev)*s.A+a; s.trust[i[:,None],torch.tensor(pts,device=s.dev)]=keep
        J=s.points(s.x[i],s.sc,True,i)[1].view(len(i),s.p1,s.K,3)[:,3:s.nd].norm(dim=-1).amax(0); o=[k for k in range(s.K) if k not in pts]; own=(J[:,o].amax(1)<1e-5)&(J[:,pts].amax(1)>1e-5)
        s.free[i[:,None],own.nonzero()[:,0]]=.03                                     # joint angles that move only these points: start pose no longer binding
        for j,q in enumerate(COCO):
            if q in pts: s.kp0[i,j,2]*=keep; s.kp[i,j,2]*=keep; s.w2[i,j]*=keep
    def stretched(s,t,a,chain=(6,8,21),share=.95,sigma=.02):
        """confirmed: limb is stretched to `share` of its length"""
        X=s.points(s.x,s.sc)[t*s.A+a]; l=float((X[chain[0]]-X[chain[1]]).norm()+(X[chain[1]]-X[chain[2]]).norm()); row=torch.zeros(s.A,s.K,device=s.dev,dtype=s.dt); row[a,chain[0]]=-1; row[a,chain[2]]=1; s.hard.append(("dist",t,row.flatten(),(share*l,sigma)))
    def contact(s,t,a,pa,b,pb,gap,sigma=.015):
        """confirmed: point pa of fighter a touches fighter b at (mean of points pb); gap = distance of the two centres in metres (glove radius + body part radius)"""
        row=torch.zeros(s.A,s.K,device=s.dev,dtype=s.dt); row[a,pa]+=1; row[b,list(pb)]-=1/len(pb); s.hard.append(("dist",t,row.flatten(),(gap,sigma)))
    def _hard(s,Y):
        """-> loss, frames, rows (n,A*K*3), residuals"""
        t=[];J=[];r=[]
        for kind,ti,row,q in s.hard:
            y=Y[ti].reshape(-1)
            if kind=="lin": J.append(row); r.append(row@y-q)
            else: v=row@y.view(-1,3); d=v.norm().clamp_min(1e-6); J.append((row[:,None]*(v/d)/q[1]).flatten()); r.append((d-q[0])/q[1])
            t.append(ti)
        return torch.tensor(t,device=s.dev),torch.stack(J),torch.stack(r)
    # ---------------------------------------------------------------- point space
    def points(s,x,sc,jac=False,i=None):
        i=slice(None) if i is None else i; fid=s.fid[i]; v=x[:,:3]; pose=s.pose0[i].index_add(1,s.b.pcol,x[:,3:s.nd]); mp=s.b.params(rv(v)@s.R0[i],pose,(s.hand[0],s.hand[1][i]),s.b.sc0[fid]+sc[fid]); o=s.b.points(mp,fid,jac); t=x[:,None,-3:]
        if not jac: return o+t
        X,J=o
        G=euler_jac(v,mp[:,3:6])                                                    # d euler / d rotation step (3x3 per frame)
        n=len(x); Jx=torch.zeros(n,s.p1,s.K,3,device=s.dev,dtype=s.dt); Jx[:,:3]=torch.einsum("nij,nikc->njkc",G,J[:,:3]); Jx[:,3:s.nd]=J[:,3:s.nd]; Jx[:,-3:]=torch.eye(3,device=s.dev,dtype=s.dt)[:,None]
        return X+t,Jx.flatten(2),torch.einsum("bs,nskc->nbkc",s.b.H["scale_comps"],J[:,s.nd:]).flatten(2)
    def terms(s,X,x,sc,full):
        """loss (float); if full also g (n,K,3) and the pentadiagonal point matrix: M0 (T,A,A,3K,3K), M1 (T-1,A,K,3), M2 (T-2,A,K)"""
        w,K,n,A,T=s.w,s.K,len(X),s.A,s.T; L={}; gm=lambda e,c:c*e/(e+c); dg=lambda e,c:(c/(e+c))**2; gn=s.gnc
        r=(s.ray@(X[:,COCO]-s.Cc[:,None])[...,None])[...,0]/w["s2d"]; e=(r*r).sum(-1); c=w["c2"]*gn; L["d2"]=(gm(e,c)*s.w2).sum(); a2=dg(e,c)*s.w2
        if w["sam2d"]: r3=(s.ray3@(X-s.Cc[:,None])[...,None])[...,0]/w["s2s"]; e=(r3*r3).sum(-1); c=w["c2s"]*gn; L["s2"]=w["sam2d"]*(gm(e,c)*s.val[:,None]*s.trust).sum(); a4=w["sam2d"]*dg(e,c)*s.val[:,None]*s.trust
        d=(X-X[:,[9,10]].mean(1,keepdim=True)-s.loc0); Md=torch.einsum("nij,nkj->nki",s.M3,d); e=(d*Md).sum(-1); c=w["c3"]*gn; L["p3"]=w["p3"]*((gm(e,c)*s.trust).sum(1)*s.val).sum(); a3=w["p3"]*dg(e,c)*s.val[:,None]*s.trust
        Y=X.view(T,A,K,3); ac=(Y[2:]-2*Y[1:-1]+Y[:-2])*s.ia[:,None]; e=(ac*ac).sum(-1); c=w["ca"]*gn; L["acc"]=.5*w["acc"]*gm(e,c).sum(); aa=.5*w["acc"]*dg(e,c)
        so=X[:,15:21,1]; i1=so[:,:].argmin(1); lo=so.gather(1,i1[:,None])[:,0]; pn=torch.relu(-so)/.01; e=(lo/.015)**2; L["floor"]=w["floor"]*((pn**2).sum()+gm(e,w["cf"]*gn).sum()); af=w["floor"]*dg(e,w["cf"]*gn)
        v=(Y[1:,:,15:21]-Y[:-1,:,15:21])[...,[0,2]]*s.fps/.15; e=(v*v).sum(-1); L["still"]=.5*w["still"]*gm(e,w["cs"]).sum(); av=.5*w["still"]*dg(e,w["cs"])
        vv=(Y[1:]-Y[:-1])*s.fps; sp=vv.norm(dim=-1).clamp_min(1e-6); ov=torch.relu(sp-s.vm); L["speed"]=w["speed"]*(ov**2).sum()
        q=X[...,[0,2]]; ro=torch.relu(q.abs()-3.15)/.05; L["rope"]=.2*w["rope"]*(ro**2).sum()
        dp=x[:,3:s.nd]; dm=dp-s.mu; L["pose"]=100*(w["rot"]*(x[:,:3]**2).sum()+w["pose"]*(s.pw*s.free*(gm(dm**2,w["cpose"]**2) if w["cpose"] else dm**2)).sum()); dv=(x.view(T,A,-1)[1:,:,3:s.nd]-x.view(T,A,-1)[:-1,:,3:s.nd]); L["pv"]=w["pv"]*400*(dv**2).sum(); L["scale"]=20*w["scale"]*((sc/.15)**2).sum()
        if A==2 and w["pen"]:
            E=torch.einsum("cek,takx->tacex",s.cap,Y); a0,a1,b0,b1=E[:,0,:,None,0],E[:,0,:,None,1],E[:,1,None,:,0],E[:,1,None,:,1]; d1,d2,rr=a1-a0,b1-b0,a0-b0; dot=lambda u,v:(u*v).sum(-1)
            aa_,ee,ff,cc,bb=dot(d1,d1).clamp_min(1e-9),dot(d2,d2).clamp_min(1e-9),dot(d2,rr),dot(d1,rr),dot(d1,d2); S_=((bb*ff-cc*ee)/(aa_*ee-bb*bb).clamp_min(1e-9)).clamp(0,1); t_=(bb*S_+ff)/ee
            S_=torch.where(t_<0,(-cc/aa_).clamp(0,1),torch.where(t_>1,((bb-cc)/aa_).clamp(0,1),S_)); t_=t_.clamp(0,1); dl=(a0+d1*S_[...,None])-(b0+d2*t_[...,None]); D=dl.norm(dim=-1).clamp_min(1e-6); pe=torch.relu(s.rad[:,None]+s.rad[None]-D)/.015; L["pen"]=w["pen"]*(pe**2).sum()
        if s.hard: ht,hJ,hr=s._hard(Y); L["hard"]=(hr**2).sum()
        tot=float(sum(L.values())); 
        if not full: return tot,L
        g=torch.zeros_like(X); M=torch.zeros(n,K,K,3,3,device=s.dev,dtype=s.dt); I=torch.eye(3,device=s.dev,dtype=s.dt); ci=torch.tensor(COCO,device=s.dev); ki=torch.arange(K,device=s.dev)
        Rr=s.ray/w["s2d"]; g.index_add_(1,ci,(Rr.mT@(r*a2[...,None])[...,None])[...,0]); M[:,ci,ci]+=Rr.mT@Rr*a2[...,None,None]
        if w["sam2d"]: Rr=s.ray3/w["s2s"]; g+=(Rr.mT@(r3*a4[...,None])[...,None])[...,0]; M[:,ki,ki]+=Rr.mT@Rr*a4[...,None,None]
        g+=torch.einsum("ka,nkx->nax",s.Cp,Md*a3[...,None]); CC=torch.einsum("ka,kb,nk->nab",s.Cp,s.Cp,a3); M+=CC[...,None,None]*s.M3[:,None,None]
        gy=g.view(T,A,K,3); z=(aa*s.ia)[...,None]*ac; gy[2:]+=z; gy[1:-1]-=2*z; gy[:-2]+=z; h=aa*s.ia**2; W=torch.zeros(T,A,K,3,device=s.dev,dtype=s.dt); W[2:]+=h[...,None]; W[1:-1]+=4*h[...,None]; W[:-2]+=h[...,None]
        M1=torch.zeros(T-1,A,K,3,device=s.dev,dtype=s.dt); M1[:-1]-=2*h[...,None]; M1[1:]-=2*h[...,None]; M2=h
        fl=torch.zeros(n,6,device=s.dev,dtype=s.dt); gl=-pn/.01*w["floor"]; fl+=(pn>0)*w["floor"]/.01**2; gl.scatter_add_(1,i1[:,None],(af*lo/.015**2)[:,None]); fl.scatter_add_(1,i1[:,None],(af/.015**2)[:,None]); g[:,15:21,1]+=gl; W.view(n,K,3)[:,15:21,1]+=fl
        kv=s.fps/.15; z=torch.zeros_like(Y[1:,:,15:21]); z[...,[0,2]]=av[...,None]*v*kv; gy[1:,:,15:21]+=z; gy[:-1,:,15:21]-=z; z=torch.zeros_like(z); z[...,0]=av*kv**2; z[...,2]=z[...,0]; W[1:,:,15:21]+=z; W[:-1,:,15:21]+=z; M1[:,:,15:21]-=z
        z=(w["speed"]*ov/sp)[...,None]*vv*s.fps; gy[1:]+=z; gy[:-1]-=z; z=(w["speed"]*ov/sp*s.fps**2)[...,None].expand(-1,-1,-1,3); W[1:]+=z; W[:-1]+=z; M1-=z
        g[...,[0,2]]+=.2*w["rope"]*ro*q.sign()/.05; W.view(n,K,3)[...,[0,2]]+=(ro>0)*.2*w["rope"]/.05**2
        M[:,ki,ki]+=torch.diag_embed(W.view(n,K,3)); M0=torch.zeros(T,A*3*K,A*3*K,device=s.dev,dtype=s.dt); Mf=M.permute(0,1,3,2,4).reshape(T,A,3*K,3*K)
        for a in range(A): M0[:,a*3*K:(a+1)*3*K,a*3*K:(a+1)*3*K]=Mf[:,a]
        if A==2 and w["pen"]:
            hit=torch.nonzero(pe>0)
            if len(hit):
                t,i,j=hit.T; nn=dl[t,i,j]/D[t,i,j][:,None]; sa,tb=S_[t,i,j],t_[t,i,j]; ca=s.cap[i,0]*(1-sa)[:,None]+s.cap[i,1]*sa[:,None]; cb=s.cap[j,0]*(1-tb)[:,None]+s.cap[j,1]*tb[:,None]
                row=torch.cat([ca[...,None]*nn[:,None],-cb[...,None]*nn[:,None]],1).flatten(1)*(-w["pen"]**.5/.015); gy.view(T,-1).index_add_(0,t,row*(pe[t,i,j]*w["pen"]**.5)[:,None]); M0.index_add_(0,t,row[:,:,None]*row[:,None])
        if s.hard: gy.view(T,-1).index_add_(0,ht,hJ*hr[:,None]); M0.index_add_(0,ht,hJ[:,:,None]*hJ[:,None])
        return tot,L,g,M0,M1,M2
    # ---------------------------------------------------------------- normal equations
    def system(s,x,sc):
        X,J,Js=s.points(x,sc,True); L,parts,g,M0,M1,M2=s.terms(X,x,sc,True); w,T,A,K,p1,k3=s.w,s.T,s.A,s.K,s.p1,3*s.K; J=J.view(T,A,p1,k3); Js=Js.view(T,A,28,k3)
        Jb=torch.zeros(T,A*p1,A*k3,device=s.dev,dtype=s.dt); Sb=torch.zeros(T,28*A,A*k3,device=s.dev,dtype=s.dt)
        for a in range(A): Jb[:,a*p1:(a+1)*p1,a*k3:(a+1)*k3]=J[:,a]; Sb[:,28*a:28*(a+1),a*k3:(a+1)*k3]=Js[:,a]
        m1=M1.reshape(T-1,1,-1); m2=M2[...,None].expand(-1,-1,-1,3).reshape(T-2,1,-1); D=(Jb@M0)@Jb.mT; E=(Jb[:-1]*m1)@Jb[1:].mT; F=(Jb[:-2]*m2)@Jb[2:].mT
        V=M0@Sb.mT; St=Sb.mT; V[:-1]+=m1.mT*St[1:]; V[1:]+=m1.mT*St[:-1]; V[:-2]+=m2.mT*St[2:]; V[2:]+=m2.mT*St[:-2]          # point matrix times scale Jacobian
        C=Jb@V; S=(Sb@V).sum(0); G=(Jb@g.view(T,-1,1))[...,0]; Gs=(Sb@g.view(T,-1,1))[...,0].sum(0); xv=x.view(T,A,p1)
        pr=torch.zeros(p1,device=s.dev,dtype=s.dt); pr[:s.nd]=w["pose"]*100; pr[:3]=w["rot"]*100; pr=pr.repeat(A); pd=pr.repeat(T,1); pd.view(T,A,p1)[...,3:s.nd]*=(s.free*s.pw).view(T,A,-1); xm=xv.clone(); xm[...,3:s.nd]-=s.mu
        if w["cpose"]: q=pd.view(T,A,p1).clone(); q[...,3:s.nd]*=(w["cpose"]**2/(xm[...,3:s.nd]**2+w["cpose"]**2))**2; pd=q.view(T,-1)
        G=G+pd*xm.view(T,-1); pv=torch.zeros(p1,device=s.dev,dtype=s.dt); pv[3:s.nd]=w["pv"]*400; pv=pv.repeat(A); dx=(x.view(T,-1)[1:]-x.view(T,-1)[:-1])*pv; G[1:]+=dx; G[:-1]-=dx
        c=torch.full((T,1),2.,device=s.dev,dtype=s.dt); c[0]=c[-1]=1; soft=D.diagonal(dim1=1,dim2=2).clone(); D.diagonal(dim1=1,dim2=2).add_(pd+c*pv); E.diagonal(dim1=1,dim2=2).sub_(pv); Gs=Gs+20*w["scale"]/.15**2*sc.flatten(); S=S+torch.eye(len(S),device=s.dev,dtype=s.dt)*20*w["scale"]/.15**2
        md=D.diagonal(dim1=1,dim2=2).clone(); return L,parts,(D,E,F,C,S,G,Gs),md,S.diagonal().clone()
    def run(s,iters=40,gnc=(16.,1.),tol=1e-3,log=False,lam=1e-3,assoc=True):
        t0=time.perf_counter(); x,sc=s.x,s.sc; s.hist=[]
        for sg in gnc:
            s.gnc=sg; lam=max(lam,1e-3)
            if assoc: s.x,s.sc=x,sc; s.reassociate(s.uv3[:,COCO] if sg==gnc[0] and s.uv3 is not None else None)
            for it in range(iters):
                L,parts,B,M,Ms=s.system(x,sc); ok=False
                for _ in range(6):
                    dx,ds=arrow(*B,lam,M,Ms); dx=dx.reshape(-1,s.p1); y,z=x+dx,sc+ds.view(-1,28); L2=s.terms(s.points(y,z),y,z,False)[0]
                    if np.isfinite(L2) and L2<L: ok=True; lam=max(lam*.2,1e-6); break
                    lam=min(max(lam*8,1e-4),1e4)
                s.hist.append((time.perf_counter()-t0,sg,L,L2 if ok else L,lam))
                if log: print(f"  gnc {sg:4.0f} it {it:2d} loss {L:10.1f} -> {L2:10.1f} lam {lam:.0e} t {time.perf_counter()-t0:.2f}",flush=True)
                if not ok: break
                x,sc=y,z
                if (L-L2)<tol*L*(3 if sg>1 else 1): break
        s.x,s.sc=x,sc; s.parts={k:round(float(v),1) for k,v in s.terms(s.points(x,sc),x,sc,False)[1].items()}; s.seconds=time.perf_counter()-t0; return s
    def result(s,cov=True):
        """X (A,T,25,3) metres; sigma (A,T,25,3): standard deviation along camera right / down / depth from the curvature of the fit"""
        X=s.points(s.x,s.sc); T,A=s.T,s.A; out=dict(X=X.view(T,A,s.K,3).transpose(0,1),x=s.x.view(T,A,-1).transpose(0,1),scale=s.sc)
        if cov:
            _,J,_=s.points(s.x,s.sc,True); L,_,B,M,Ms=s.system(s.x,s.sc); _,_,S=arrow(*B,0.,M,Ms,True); p=s.p1; sg=[]
            for a in range(A):
                P=S[:,a*p:(a+1)*p,a*p:(a+1)*p]; j=torch.einsum("npkx,nyx->npky",J.view(T,A,p,s.K,3)[:,a],s.cam.R); sg.append(torch.einsum("npky,npq,nqky->nky",j,P,j).clamp_min(0).sqrt())
            out["sigma"]=torch.stack(sg)
        return out
