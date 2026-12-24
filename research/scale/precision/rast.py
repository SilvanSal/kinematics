import numpy as np,torch
def raster(P,Z,F,hw,K=24):
    """P (V,2) px, Z (V) depth, F (T,3); returns depth map, face id map. brute force per-triangle windows"""
    h,w=hw;P=torch.as_tensor(P,dtype=torch.float32);Z=torch.as_tensor(Z,dtype=torch.float32);F=torch.as_tensor(np.asarray(F).astype(np.int64))
    t=P[F];z=Z[F];mn=t.amin(1).floor();mx=t.amax(1).ceil();sz=(mx-mn).amax(1)
    keep=(mx[:,0]>=0)&(mx[:,1]>=0)&(mn[:,0]<w)&(mn[:,1]<h)&(z.amin(1)>.1)
    area=(t[:,1,0]-t[:,0,0])*(t[:,2,1]-t[:,0,1])-(t[:,1,1]-t[:,0,1])*(t[:,2,0]-t[:,0,0]);keep&=area.abs()>1e-9
    D=torch.full((h*w,),1e9);I=torch.full((h*w,),-1,dtype=torch.long)
    pix=[];dep=[];fid=[]
    for lo,hi in ((0,4),(4,8),(8,16),(16,32),(32,64),(64,160)):
        s=torch.nonzero(keep&(sz<=hi)&(sz>lo))[:,0] if lo else torch.nonzero(keep&(sz<=hi))[:,0]
        if not len(s): continue
        g=torch.arange(hi+1,dtype=torch.float32);yy,xx=torch.meshgrid(g,g,indexing="ij")
        for c in s.split(max(1,4_000_000//(hi+1)**2)):
            q=mn[c][:,None]+torch.stack([xx.ravel(),yy.ravel()],1)[None];a,b,d=t[c,0][:,None],t[c,1][:,None],t[c,2][:,None]
            A=area[c][:,None]
            w1=((q[...,0]-a[...,0])*(d[...,1]-a[...,1])-(q[...,1]-a[...,1])*(d[...,0]-a[...,0]))/A
            w2=((b[...,0]-a[...,0])*(q[...,1]-a[...,1])-(b[...,1]-a[...,1])*(q[...,0]-a[...,0]))/A
            w0=1-w1-w2;ok=(w0>=-1e-4)&(w1>=-1e-4)&(w2>=-1e-4)&(q[...,0]>=0)&(q[...,0]<w)&(q[...,1]>=0)&(q[...,1]<h)
            zz=w0*z[c,0][:,None]+w1*z[c,1][:,None]+w2*z[c,2][:,None]
            pix.append((q[...,1]*w+q[...,0])[ok].long());dep.append(zz[ok]);fid.append(c[:,None].expand_as(ok)[ok])
    if not pix: return D.reshape(h,w).numpy(),I.reshape(h,w).numpy()
    pix,dep,fid=map(torch.cat,(pix,dep,fid));o=torch.argsort(dep,descending=True);D[pix[o]]=dep[o];I[pix[o]]=fid[o]
    # ensure nearest wins (index_put order is sequential on CPU for sorted input; verify with amin)
    D2=torch.full((h*w,),1e9).scatter_reduce(0,pix,dep,"amin");m=dep==D2[pix];I[pix[m]]=fid[m]
    return D2.reshape(h,w).numpy(),I.reshape(h,w).numpy()
