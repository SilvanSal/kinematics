"""MHR body reduced to the 25 tracked points, exact (no mesh). One table set per run, both fighters in one batch.
  X_k = height_k * sum_s ( W_ks t_s + s_s R_s m_ks )   m_ks = lumped skinning moments (rest shape + pose correctives)
pack() builds the tables once from the TorchScript MHR model + SAM head buffers; Body.points() gives points and Jacobian."""
import torch,sys,glob,warnings,roma
warnings.filterwarnings("ignore")
BODY=list(range(21))+[41,62,30,51]                       # 21 body points, r wrist, l wrist, r fist, l fist (MHR70 numbers)
PELVIS=(9,10); LN2=0.6931471805599453
def q2m(q):
    q=q/q.norm(dim=-1,keepdim=True); x,y,z,w=q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).unflatten(-1,(3,3))
def exyz(e):                                             # Rz Ry Rx
    c,s=torch.cos(e),torch.sin(e); cx,cy,cz=c.unbind(-1); sx,sy,sz=s.unbind(-1)
    return torch.stack([cy*cz,-cx*sz+sx*sy*cz,sx*sz+cx*sy*cz,cy*sz,cx*cz+sx*sy*sz,-sx*cz+cx*sy*sz,-sy,sx*cy,cx*cy],-1).unflatten(-1,(3,3))
def rv(v):
    th=(v*v).sum(-1).add(1e-16).sqrt()[...,None,None]; z=torch.zeros_like(v[...,0]); x,y,w=v.unbind(-1)
    K=torch.stack([z,-w,y,w,z,-x,-y,x,z],-1).unflatten(-1,(3,3)); I=torch.eye(3,device=v.device,dtype=v.dtype)
    return I+torch.sin(th)/th*K+(1-torch.cos(th))/th**2*(K@K)
def euler_jac(v,g):
    """d(ZYX euler of rv(v)@R0)/dv, g = the euler angles (z,y,x) at v"""
    th2=(v*v).sum(-1).add(1e-12)[...,None,None]; th=th2.sqrt(); z=torch.zeros_like(v[...,0]); x,y,w=v.unbind(-1); K=torch.stack([z,-w,y,w,z,-x,-y,x,z],-1).unflatten(-1,(3,3)); I=torch.eye(3,device=v.device,dtype=v.dtype)
    small=th<1e-2; Jl=I+torch.where(small,.5-th2/24,(1-torch.cos(th))/th2)*K+torch.where(small,1/6-th2/120,(th-torch.sin(th))/(th2*th))*(K@K)
    a,b=g[...,0],g[...,1]; ca,sa,cb,sb=a.cos(),a.sin(),b.cos(),b.sin(); cb=torch.where(cb.abs()<1e-4,torch.full_like(cb,1e-4),cb); o=torch.zeros_like(a)
    Ei=torch.stack([ca*sb/cb,sa*sb/cb,o+1,-sa,ca,o,ca/cb,sa/cb,o],-1).unflatten(-1,(3,3)); return Ei@Jl
class Body:
    def __init__(s,mhr,H,shapes,scales,heights=None,dev="cpu",dt=torch.float32,points=BODY):
        """mhr: TorchScript MHR (cpu); H: dict of SAM head buffers; shapes (F,45), scales (F,28) one row per fighter; heights (F) metres or None"""
        f=lambda x:x.double(); ct=mhr.character_torch; L=ct.linear_blend_skinning; nV,nJ,K=18439,127,len(points); F=len(shapes)
        KM=f(H["keypoint_mapping"][points]); kv,kj=KM[:,:nV],KM[:,nV:]
        vi=L.vert_indices_flattened.long(); ji=L.skin_indices_flattened.long(); w=f(L.skin_weights_flattened)
        use=(kv.abs()>0).any(0)[vi]; vi,ji,w=vi[use],ji[use],w[use]; ib=f(L.inverse_bind_pose); Rb,tb,sb=q2m(ib[:,3:7]),ib[:,:3],ib[:,7]
        kw=kv[:,vi]*w; W=torch.zeros(K,nJ,dtype=torch.double).index_add(1,ji,kw)
        PK,PJ=torch.nonzero(torch.zeros(K,nJ,dtype=torch.double).index_add(1,ji,kw.abs())+kj.abs()>0,as_tuple=True); look=torch.full((K,nJ),-1); look[PK,PJ]=torch.arange(len(PK))
        m0=[]
        for a in range(F):
            rest=f(ct.blend_shape.base_shape)[vi]+torch.einsum("nvd,n->vd",f(ct.blend_shape.shape_vectors[:,vi]),f(shapes[a]).cpu())
            pt=torch.einsum("eij,ej->ei",Rb[ji],rest*sb[ji,None])+tb[ji]; m0.append(torch.zeros(K,nJ,3,dtype=torch.double).index_add(1,ji,kw[...,None]*pt[None])[PK,PJ])
        pc=mhr.pose_correctives_model.pose_dirs_predictor; l0,l2=getattr(pc,"0"),getattr(pc,"2"); A=torch.sparse_coo_tensor(l0.sparse_indices,l0.sparse_weight,l0.sparse_shape).to_dense().double()
        c=torch.einsum("eij,ejh->eih",Rb[ji]*sb[ji,None,None],f(l2.weight).reshape(nV,3,-1)[vi]); C=torch.zeros(len(PK),3,c.shape[-1],dtype=torch.double)
        for k in range(K):
            e=torch.nonzero(kw[k])[:,0]
            if len(e): C.index_add_(0,look[k,ji[e]],kw[k,e][:,None,None]*c[e])
        hu=C.abs().amax((0,1))>1e-7*C.abs().max(); T=lambda x:x.to(dev,dt)
        s.C=T(C[:,:,hu]).flatten(0,1); s.A=T(A[hu]); s.m0=T(torch.stack(m0)); s.w=T((W+kj)[PK,PJ]); s.S=T(torch.zeros(K,len(PK),dtype=torch.double).index_put((PK,torch.arange(len(PK))),torch.ones(len(PK),dtype=torch.double)))
        sk=ct.skeleton; par=sk.joint_parents.long().tolist(); dep=[0]*nJ
        for j in range(nJ): dep[j]=0 if par[j]<0 else dep[par[j]]+1
        need=set()
        for j in set(PJ.tolist()):
            while j>=0: need.add(j); j=par[j]
        js=sorted(need,key=lambda j:(dep[j],j)); pos={j:i for i,j in enumerate(js)}; s.nj=len(js); s.ord=torch.tensor(js,device=dev); s.levels=[]
        for d in range(max(dep[j] for j in js)+1):
            q=[j for j in js if dep[j]==d]; s.levels.append((torch.tensor([pos[j] for j in q],device=dev),torch.tensor([pos.get(par[j],0) for j in q],device=dev)))
        s.pj=torch.tensor([pos[j] for j in PJ.tolist()],device=dev); s.off=T(f(sk.joint_translation_offsets))[s.ord]; s.pre=T(q2m(f(sk.joint_prerotations)))[s.ord]
        anc=torch.zeros(s.nj,s.nj,dtype=torch.double)
        for j in js:
            a=j
            while a>=0: anc[pos[a],pos[j]]=1; a=par[a]
        D=T(anc[:,s.pj.cpu()][:,None,:]*s.S.cpu().double()[None])                  # (joint, point, pair) subtree sums
        s.PT=T(f(ct.parameter_transform.parameter_transform)); s.H={k:(T(v) if v.is_floating_point() else v.to(dev)) for k,v in H.items() if k!="keypoint_mapping"}
        s.dev,s.dt,s.K,s.F=dev,dt,K,F; s.sc0=T(scales)
        hands=set(s.H["hand_joint_idxs_left"].tolist()+s.H["hand_joint_idxs_right"].tolist())
        s.pose_cols=[q for q in range(6,136) if q not in hands and float(s.PT[:,q].abs().sum())>0]; s.np=len(s.pose_cols)
        cols=torch.tensor([3,4,5]+s.pose_cols+list(range(136,204)),device=dev); sub=s.PT.reshape(nJ,7,-1)[s.ord][:,:,cols]
        j,d,q=torch.nonzero(sub,as_tuple=True); s.sd,s.sq,s.sc=d,q,sub[j,d,q]; s.uj,s.uinv=torch.unique(j,return_inverse=True); s.nc=len(cols)
        s.Du=D[s.uj].reshape(-1,D.shape[-1]); s.wu=(s.Du@s.w).reshape(1,len(s.uj),K,1); s.pcol=torch.tensor(s.pose_cols,device=dev)-6
        z=s.PT.reshape(nJ,7,-1)[2:,3:6][:,:,cols]; seen=torch.nonzero(s.A.abs().sum(0).reshape(-1,6).sum(1))[:,0]; m_=torch.zeros(nJ-2,dtype=torch.bool,device=dev); m_[seen]=True
        s.cj,s.cd,s.cq=torch.nonzero(z*m_[:,None,None],as_tuple=True); s.cc=z[s.cj,s.cd,s.cq]                       # every joint whose angle moves the correctives
        s.Az=s.A[:,(6*s.cj[:,None]+torch.arange(6,device=dev)).reshape(-1)].reshape(-1,len(s.cj),6); s.k=torch.ones(F,device=dev,dtype=dt)
        if heights is not None:                                                    # scale so that the standing body has the known height
            for a in range(F):
                full=torch.cat([torch.zeros(1,136,device=dev,dtype=dt),s.scales(s.sc0[a:a+1])],1); s._hands(full,torch.zeros(1,108,device=dev,dtype=dt))
                v=mhr(f(shapes[a]).float().cpu()[None],full.float().cpu(),torch.zeros(1,72))[0][0]/100; s.k[a]=heights[a]/float(v[:,1].max()-v[:,1].min())
        s.info=dict(points=K,verts=int((kv.abs()>0).any(0).sum()),pairs=len(PK),joints=s.nj,hidden=int(hu.sum()),cols=s.nc)
    def scales(s,sc): return s.H["scale_mean"]+sc@s.H["scale_comps"]
    def hand_params(s,hand):
        """constant during the fit: compute once, pass to params()"""
        f=torch.zeros(len(hand),136,device=s.dev,dtype=s.dt); s._hands(f,hand); i=torch.cat([s.H["hand_joint_idxs_left"],s.H["hand_joint_idxs_right"]]); return i,f[:,i]
    def _hands(s,full,hand):
        from sam_3d_body.models.modules.mhr_utils import compact_cont_to_model_params_hand as cc
        H=s.H; m,C=H["hand_pose_mean"],H["hand_pose_comps"]; full[:,H["hand_joint_idxs_left"]]=cc(m+hand[:,:54]@C).to(full); full[:,H["hand_joint_idxs_right"]]=cc(m+hand[:,54:]@C).to(full)
    def params(s,R,pose,hand,sc):
        """R (N,3,3) body rotation in the y-up ring frame, pose (N,130+), hand (N,108), sc (N,28) -> MHR model parameters (N,204)"""
        g=roma.rotmat_to_euler("ZYX",R); full=torch.cat([torch.zeros_like(g),g,pose[:,:130]],1); 
        if isinstance(hand,tuple): full[:,hand[0]]=hand[1]
        else: s._hands(full,hand)
        return torch.cat([full,s.scales(sc)],1)
    def points(s,mp,fid,jac=False):
        """mp (N,204), fid (N) fighter number -> X (N,K,3) metres, without translation; jac: also dX/d(euler3, pose, scale68) (N,nc,K,3)"""
        N=len(mp); jp=(mp@s.PT[:,:204].T).reshape(N,127,7); f=exyz(jp[:,2:,3:6]); r6=torch.cat([f[...,0],f[...,1]],-1)-torch.tensor([1.,0,0,0,1,0],device=s.dev,dtype=s.dt)
        h=torch.relu(r6.flatten(1)@s.A.T); m=s.m0[fid]+(h@s.C.T).reshape(N,-1,3); J=jp[:,s.ord]; e=J[...,3:6]; lt=J[...,:3]+s.off; lR=s.pre@exyz(e); ls=torch.exp2(J[...,6])
        Rg=torch.empty_like(lR); tg=torch.empty_like(lt); sg=torch.empty_like(ls); Rp=torch.eye(3,device=s.dev,dtype=s.dt).expand(N,s.nj,3,3).clone(); sp=torch.ones_like(sg)
        for i,(a,p) in enumerate(s.levels):
            if i==0: Rg[:,a],tg[:,a],sg[:,a]=lR[:,a],lt[:,a],ls[:,a]; continue
            P,tp,q=Rg[:,p],tg[:,p],sg[:,p]; Rp[:,a],sp[:,a]=P,q; Rg[:,a]=P@lR[:,a]; tg[:,a]=tp+q[...,None]*(P@lt[:,a,:,None])[...,0]; sg[:,a]=q*ls[:,a]
        Q=Rg[:,s.pj]*sg[:,s.pj][...,None,None]; Xp=s.w[:,None]*tg[:,s.pj]+(Q@m[...,None])[...,0]; k=s.k[fid][:,None,None]/100; X=(s.S@Xp)*k
        if not jac: return X
        nu=len(s.uj); Y=(s.Du@Xp).reshape(N,nu,s.K,3)-s.wu*tg[:,s.uj][:,:,None]; e_=e[:,s.uj]; c,sn=torch.cos(e_),torch.sin(e_); o=torch.zeros_like(c[...,0])
        ax=torch.stack([c[...,1]*c[...,2],c[...,1]*sn[...,2],-sn[...,1],-sn[...,2],c[...,2],o,o,o,o+1],-1).unflatten(-1,(3,3)); Rpu,spu=Rp[:,s.uj],sp[:,s.uj]; axw=ax@(Rpu@s.pre[s.uj]).mT; axt=spu[...,None,None]*Rpu.mT
        u,d=s.uinv,s.sd; out=torch.zeros(N,s.nc,s.K,3,device=s.dev,dtype=s.dt)
        for lo,hi in ((0,3),(3,6),(6,7)):
            z=torch.nonzero((d>=lo)&(d<hi))[:,0]
            if not len(z): continue
            v=torch.linalg.cross(axw[:,u[z],d[z]-3][:,:,None].expand(-1,-1,s.K,-1),Y[:,u[z]],dim=-1) if lo==3 else s.wu[:,u[z]]*axt[:,u[z],d[z]][:,:,None] if lo==0 else Y[:,u[z]]*LN2
            out.index_add_(1,s.sq[z],v*s.sc[z][:,None,None])
        fz=f[:,s.cj]; c,sn=torch.cos(jp[:,2:,3:6][:,s.cj]),torch.sin(jp[:,2:,3:6][:,s.cj]); o=torch.zeros_like(c[...,0])                       # pose correctives
        al=torch.stack([c[...,1]*c[...,2],c[...,1]*sn[...,2],-sn[...,1],-sn[...,2],c[...,2],o,o,o,o+1],-1).unflatten(-1,(3,3))[:,torch.arange(len(s.cj),device=s.dev),s.cd]
        df=torch.cat([torch.linalg.cross(al,fz[...,0],dim=-1),torch.linalg.cross(al,fz[...,1],dim=-1)],-1)
        dh=torch.einsum("nzq,hzq->nzh",df,s.Az)*(h>0).to(s.dt)[:,None]; dm=torch.zeros(N,s.nc,len(s.pj),3,device=s.dev,dtype=s.dt); dm.index_add_(1,s.cq,(dh@s.C.T).reshape(N,len(s.cj),-1,3)*s.cc[:,None,None])
        used=torch.unique(s.cq); v=torch.einsum("npij,nqpj->nqpi",Q,dm[:,used]); out[:,used]+=torch.einsum("kp,nqpi->nqki",s.S,v)
        return X,out*k[:,None]
