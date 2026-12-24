"""Block-pentadiagonal + border ("arrow") solver, parallel in time: two frames -> one super block, then cyclic reduction (log2 T levels of batched
Cholesky / triangular solves / matrix products). Works in float32 because the system is Jacobi-scaled first. Also gives marginal covariances."""
import torch
st=torch.linalg.solve_triangular
def supers(D,E,F):
    """D (T,p,p), E (T-1,p,p) = H[i,i+1], F (T-2,p,p) = H[i,i+2]  ->  A (T/2,2p,2p), B (T/2-1,2p,2p)"""
    T,p=D.shape[:2]; odd=T%2
    if odd: D=torch.cat([D,torch.eye(p,device=D.device,dtype=D.dtype)[None]]); z=torch.zeros_like(D[:1]); E=torch.cat([E,z]); F=torch.cat([F,z])
    a=D[0::2]; b=D[1::2]; e=E[0::2]; A=torch.cat([torch.cat([a,e],2),torch.cat([e.mT,b],2)],1); f0,f1,e1=F[0::2],F[1::2],E[1::2]
    return A,torch.cat([torch.cat([f0,torch.zeros_like(f0)],2),torch.cat([e1,f1],2)],1),odd
def bcr(A,B,r,cov=False):
    """symmetric block tridiagonal solve; r (n,q,m). cov: also diagonal blocks of the inverse and the (i,i+1) blocks"""
    n=len(A)
    if n==1:
        L=torch.linalg.cholesky_ex(A)[0]; x=torch.cholesky_solve(r,L)
        return (x,torch.cholesky_inverse(L),A[:0]) if cov else x
    ne,no=(n+1)//2,n//2; Ao=A[1::2]; L=torch.linalg.cholesky_ex(Ao)[0]; q=A.shape[1]
    hasR=no if n%2 else no-1                                     # odd blocks with a right neighbour
    PQ=torch.cat([B[0::2].mT,torch.cat([B[1::2],B.new_zeros(no-hasR,q,q)]) ,r[1::2]],2); Z=st(L,PQ,upper=False); P,Q,y=Z[:,:,:q],Z[:,:,q:2*q],Z[:,:,2*q:]
    Ae=A[0::2].clone(); re=r[0::2].clone(); PY=P.mT@torch.cat([P,Q,y],2)          # P^T[P Q y]
    Ae[:no]-=PY[:,:,:q]; re[:no]-=PY[:,:,2*q:]; Be=-PY[:hasR,:,q:2*q]; QY=Q[:hasR].mT@torch.cat([Q[:hasR],y[:hasR]],2); Ae[1:1+hasR]-=QY[:,:,:q]; re[1:1+hasR]-=QY[:,:,q:]
    out=bcr(Ae,Be,re,cov); xe=out[0] if cov else out; xr=torch.cat([xe[1:1+hasR],xe.new_zeros(no-hasR,*xe.shape[1:])]); xo=st(L.mT,y-P@xe[:no]-Q@xr,upper=True)
    x=torch.empty_like(r); x[0::2]=xe; x[1::2]=xo
    if not cov: return x
    Se,Sx=out[1],out[2]; K=st(L.mT,torch.cat([P,Q],2),upper=True); KP,KQ=K[:,:,:q],K[:,:,q:]; z=Se.new_zeros(no-hasR,q,q); S1=Se[:no]; S2=torch.cat([Se[1:1+hasR],z]); S12=torch.cat([Sx[:hasR],z])
    Col=-(KP@S1+KQ@S12.mT); Cor=-(KP@S12+KQ@S2); So=torch.cholesky_inverse(L)-Col@KP.mT-Cor@KQ.mT
    S=torch.empty_like(A); S[0::2]=Se; S[1::2]=So; X=A.new_empty(n-1,q,q); X[0::2]=Col.mT; X[1::2]=Cor[:hasR]
    return x,S,X
def arrow(D,E,F,C,S,g,gs,lam,M,Ms,cov=False):
    """solve [[H, C],[C^T, S]] [x; s] = -[g; gs] with damping lam*M (diagonals). C (T,p,b) border of the shot-wide variables"""
    T,p=D.shape[:2]; D=D.clone(); D.diagonal(dim1=1,dim2=2).add_(lam*M); j=D.diagonal(dim1=1,dim2=2).clamp_min(1e-12).rsqrt()     # Jacobi scaling
    D=D*j[:,:,None]*j[:,None]; E=E*j[:-1,:,None]*j[1:,None]; F=F*j[:-2,:,None]*j[2:,None]; r=torch.cat([-g[...,None],C],2)*j[...,None]
    D.diagonal(dim1=1,dim2=2).add_(2e-6 if D.dtype==torch.float32 else 0.)
    A,B,odd=supers(D,E,F); r=torch.cat([r,torch.zeros_like(r[:1])]) if odd else r; R=r.reshape(len(A),2*p,-1); o=bcr(A,B,R,cov); x=(o[0] if cov else o).reshape(-1,p,R.shape[2])[:T]*j[...,None]
    Sd=S+torch.diag(lam*Ms); CZ=torch.einsum("tpb,tpc->bc",C,x[...,1:]); sch=Sd-CZ; ds=torch.linalg.solve(sch.double(),(-gs-torch.einsum("tpb,tp->b",C,x[...,0])).double()).to(g)
    dx=x[...,0]-x[...,1:]@ds
    if not cov: return dx,ds
    Sg=o[1]; Sg=torch.stack([Sg[:,:p,:p],Sg[:,p:,p:]],1).reshape(-1,p,p)[:T]*j[:,:,None]*j[:,None]; Zc=x[...,1:]; return dx,ds,Sg+Zc@torch.linalg.inv(sch.double()).to(g)@Zc.mT
