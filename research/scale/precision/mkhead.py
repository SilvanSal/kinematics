import os;os.environ["HF_HUB_OFFLINE"]="1"
from core import *
import torch,time
sys.path.insert(0,R+r"\third_party\sam-3d-body")
from sam_3d_body import load_sam_3d_body_hf
t=time.time();m,c=load_sam_3d_body_hf("facebook/sam-3d-body-dinov3",device="cpu");h=m.head_pose;print(type(h),time.time()-t)
at={}
for n in dir(h):
    if n.startswith("__") : continue
    v=getattr(h,n,None) if n not in("mhr",) else None
    if torch.is_tensor(v): at[n]=v.detach().clone()
print({k:tuple(v.shape) for k,v in at.items()})
torch.jit.save(h.mhr,S+"/mhr_cpu.pt");torch.save(at,S+"/head_at.pt")
print(h.replace_hands_in_pose.__func__.__qualname__)
import inspect;print(inspect.getsource(type(h).replace_hands_in_pose))
print({k:v for k,v in c.MODEL.items() if k in("PROMPT_ENCODER","DECODER","IMAGE_SIZE")})
