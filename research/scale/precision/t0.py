from body import *
import time
torch.set_num_threads(8)
h=Head();ra=raw()[10];T=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32)
sh=T(np.median(ra["shape"],0));b=Body(h,sh);print("verts",len(b.vi))
n=400;g=T(ra["global_rot"][:n]);p=T(ra["body_pose"][:n]);ha=T(ra["hand_pose"][:n]);sc=T(ra["scale"][:n])
k,J,st=b(g,p,ha,sc);e=(k*FL-T(ra["kp3d"][:n])).norm(dim=-1)*1000;print("fast vs SAM stored mm",e.median(),e.max(),"(shape median)")
p.requires_grad_(True);t=time.time()
for _ in range(5): k,_,_=b(g,p,ha,sc);k.pow(2).sum().backward()
print("fwd+bwd ms",(time.time()-t)/5*1000)
t=time.time();v=full_verts(h,g[:8],p[:8].detach(),ha[:8],sc[:8],T(ra["shape"][:8]));print(v.shape,time.time()-t)
