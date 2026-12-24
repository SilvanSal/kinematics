from core import *
import torch,roma,types,warnings;warnings.filterwarnings("ignore")
sys.path.insert(0,R+r"\third_party\sam-3d-body")
import importlib.util
from fastmhr import FastKP,rot as qrot
from sam_3d_body.models.modules.mhr_utils import compact_cont_to_model_params_hand
class Head:
    def __init__(s,dev="cpu"):
        for k,v in torch.load(S+"/head_at.pt",map_location="cpu").items(): setattr(s,k,v.to(dev))
        s.mhr=torch.jit.load(S+"/mhr_cpu.pt",map_location=dev).eval()
        for p in s.mhr.parameters(): p.requires_grad_(False)
    def replace_hands_in_pose(s,full,hand):
        l,r=hand[:,:54],hand[:,54:]
        full=full.clone()
        full[:,s.hand_joint_idxs_left]=compact_cont_to_model_params_hand(s.hand_pose_mean+l@s.hand_pose_comps)
        full[:,s.hand_joint_idxs_right]=compact_cont_to_model_params_hand(s.hand_pose_mean+r@s.hand_pose_comps)
        return full
FL=torch.tensor([1.,-1.,-1.])
class Body(FastKP):
    """keypoints in FLIPPED camera frame (x right,y down,z fwd), metres; Rcam: body rot in camera frame"""
    def kp(s,Rm,pose,hand,scale,verts=False):
        """Rm (N,3,3) rotation in MHR's own frame (y up); returns y-up points"""
        g=roma.rotmat_to_euler("ZYX",Rm);return s(g,pose,hand,scale,verts)
def full_verts(h,g,pose,hand,scale,shape):
    n=len(g);full=torch.cat([torch.zeros_like(g),g,pose[:,:130]],1);full=h.replace_hands_in_pose(full,hand)
    mp=torch.cat([full,h.scale_mean[None]+scale@h.scale_comps],1)
    v,st=h.mhr(shape,mp,torch.zeros(n,72,device=g.device));return v/100
