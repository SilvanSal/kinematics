import sys,time,pickle,numpy as np,torch,warnings,io,contextlib
warnings.filterwarnings("ignore"); sys.dont_write_bytecode=True
R=r"C:\Users\Admin\Documents\Programming\Movement_Analysis"; sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.abspath(__file__))+r"\..\frozen"]; sys.path.append(R); sys.path.append(R+r"\third_party\sam-3d-body")
from ma import pose3d_sam as P
def load():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): return P.load()
CL={"ty":("yt_0vnOfawuQF4_5-13","cache_sam_raw_10_9+948.pkl","cache_3d_sam3d_10_9+948.pkl",[10,9],(1.78,1.88)),
    "al":("yt_isLkzN3d7rA","cache_sam_raw_llm1_19+192.pkl","cache_3d_sam3d_llm1_19+192.pkl",[1,19],(1.905,1.816))}
def pk(c,i): return pickle.load(open(R+rf"\out\{CL[c][0]}\{CL[c][i]}","rb"))
class Patch:
    """swap the heavy MHR for the subset version inside the project's own functions (in memory only)"""
    def __init__(s,est): s.h=est.model.head_pose; s.of=s.h.mhr_forward; s.om=s.h.mhr
    def on(s,corr=True):
        from fastmhr import FastKP
        cache={}
        h,of=s.h,s.of
        def f(z,grot,pose,hand,scale,shape,expr=None,return_keypoints=False,return_joint_coords=False,return_model_params=False,do_pcblend=True,**k):
            if return_joint_coords or not return_keypoints: return of(z,grot,pose,hand,scale,shape,expr,return_keypoints=return_keypoints,return_joint_coords=return_joint_coords,return_model_params=return_model_params,do_pcblend=do_pcblend,**k)
            key=(float(shape[0].sum()),corr)
            if key not in cache: cache[key]=FastKP(h,shape[0].detach(),correctives=corr)
            return None,cache[key](grot,pose,hand,scale)[0]
        h.mhr_forward=f
    def off(s): s.h.mhr_forward=s.of
