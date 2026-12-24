"""Which 2D detection belongs to which limb?  Per limb pair (arms, legs) and fighter one hidden state per frame and side: own detection, the OTHER side's detection,
an extra candidate (glove / wristband evidence ...), or none (the network's own robust 2D term, the body model and the motion carry the limb).  Best path over time by
dynamic programming over the joint state of both sides, so one piece of evidence cannot serve both limbs.  Runs before each stage of the fit with the current fit as reference."""
import numpy as np
LIMBS=(((9,7),(10,8)),((15,13),(16,14)))                                      # ((left end, left middle), (right end, right middle)) in COCO numbers
P0=dict(sig=.14,cap=16.,none=3.,other=2.,same=16.,sw=1.5,vmax=9.,capv=6.,lowconf=1.)
def associate(kp,ref,mpp,fps,extra=None,p=None):
    """kp (T,17,3) pixels + weight; ref (T,17,2) where the reference body puts the same points; mpp (T) metres per pixel; extra {coco: (T,M,3)} more candidates.
    -> new kp (T,17,3), states {end joint: (T) int, 0 own 1 other 2.. extra, last none}"""
    p={**P0,**(p or {})}; out=kp.copy(); T=len(kp); st={}; gm=lambda e,c:c*e/(e+c)
    for (l,lm),(r,rm) in LIMBS:
        C=[]                                                                    # candidates (T,S,3) per side
        for j,o in ((l,r),(r,l)): C.append(np.concatenate([kp[:,[j,o]],*( [extra[j]] if extra and j in extra else [np.zeros((T,0,3))])],1))
        S=[c.shape[1]+1 for c in C]; U=[]
        for (j,_),c in zip(((l,lm),(r,rm)),C):
            d=np.linalg.norm(c[...,:2]-ref[:,j][:,None],axis=-1)*mpp[:,None]; u=gm((d/p["sig"])**2,p["cap"])+p["lowconf"]*(1-c[...,2]); u[:,1]+=p["other"]; u[c[...,2]<=0]=1e6; U.append(np.c_[u,np.full(T,p["none"])])
        J=U[0][:,:,None]+U[1][:,None]                                          # both sides together
        a,b=C[0][...,:2],C[1][...,:2]; sep=np.linalg.norm(a[:,:,None]-b[:,None],axis=-1)*mpp[:,None,None]; rs=np.linalg.norm(ref[:,l]-ref[:,r],axis=-1)*mpp; J[:,:-1,:-1]+=np.minimum((np.maximum(rs[:,None,None]-sep,0)/.07)**2,p["same"])   # two limbs on one spot although the body has them apart
        J[:,0,1]+=1e6; J[:,1,0]+=1e6; J=J.reshape(T,-1); n=S[0]*S[1]; ia,ib=np.divmod(np.arange(n),S[1])
        def move(c,i,t):
            m=np.zeros((n,n)); ok=(i[:,None]<c.shape[1])&(i[None]<c.shape[1]); q=np.concatenate([c[...,:2],np.zeros((T,1,2))],1); d=np.linalg.norm(q[t][i][None]-q[t-1][i][:,None],axis=-1)*mpp[t]; return np.where(ok,gm((d*fps/p["vmax"])**2,p["capv"]),0)+p["sw"]*(i[:,None]!=i[None])
        cost=J[0]; back=np.zeros((T,n),int)
        for t in range(1,T): m=cost[:,None]+move(C[0],ia,t)+move(C[1],ib,t); back[t]=m.argmin(0); cost=m.min(0)+J[t]
        k=np.zeros(T,int); k[-1]=cost.argmin()
        for t in range(T-1,0,-1): k[t-1]=back[t][k[t]]
        for (j,jm),om,c,s in (((l,lm),rm,C[0],ia[k]),((r,rm),lm,C[1],ib[k])):
            i=np.arange(T); no=s==c.shape[1]; out[:,j]=np.where(no[:,None],kp[:,j]*[1,1,0],c[i,np.minimum(s,c.shape[1]-1)]); m=np.where((s==1)[:,None],kp[:,om],kp[:,jm]); far=np.linalg.norm(m[:,:2]-ref[:,jm],axis=-1)*mpp>.12
            m[(s!=0)&(s!=1)&far,2]=0; out[:,jm]=m; st[j]=s                      # the detector traces a limb as a chain: end rejected -> middle only if the body agrees
    return out,st
