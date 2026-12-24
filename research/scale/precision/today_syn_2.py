import os;os.environ["CUDA_VISIBLE_DEVICES"]=""
from fit_syn_2 import *
from ma import refine as RF
import types
class HP:
    def mhr_forward(s,z,g,pose,hand,scale,shape,expr=None,return_keypoints=False,return_joint_coords=False,return_model_params=False,do_pcblend=True,**k):
        if not hasattr(s,"b"): s.b=Body(h,shape[0].detach())
        n=len(g)
        if not return_keypoints: return full_verts(h,g,pose,hand,scale,shape)
        kp=s.b(g,pose,hand,scale)[0];o=[torch.zeros(n,2,3),kp]
        if return_joint_coords:o.append(torch.zeros(n,127,3))
        if return_model_params:o.append(torch.zeros(n,204))
        return tuple(o)
D1={};D0_={}
for t,ht in((10,1.816),(9,1.88)):
    est=types.SimpleNamespace(model=types.SimpleNamespace(head_pose=HP()))
    for a,b in((122,136),(160,174),(230,272),(278,299)):
        fr=[f for f in range(a,b) if ("A",f,t) in S_];L=[S_["A",f,t] for f in fr];r={k:np.array([np.asarray(l[k]) for l in L]) for k in L[0]};r["frames"]=np.array(fr);r["focal"]=np.array([float(np.ravel(x)[0]) for x in r["focal"]]);r["joints"]=np.zeros((len(fr),127,3));r["markers"]=np.zeros((len(fr),1,3))
        o=[]
        for f in fr:
            bx,kk=Y[f][640];bb=S_box[f,t];d=[np.abs(x-bb).max() for x in bx];o.append(kk[int(np.argmin(d))] if min(d)<200 else np.zeros((17,3)))
        q=RF.refine(r,np.array(o),est,60.,np.array([0]),size=(1920,1080),height_m=ht,log=False)
        for i,f in enumerate(fr):
            Rm=cam(f)[0];D1[f,t]=(q["kp3d"][i])@Rm
print("");show("today: SAM(assumed lens)+refine",D1);show(" touching",D1,sel=lambda f,t:TOUCH[f]);show(" apart",D1,sel=lambda f,t:not TOUCH[f]);show(" zoomed",D1,sel=lambda f,t:cam(f)[1]>18000)
