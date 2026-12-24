import os;os.environ["HF_HUB_OFFLINE"]="1"
from core import *
import torch,cv2,time,io,contextlib
import common
torch.cuda.set_per_process_memory_fraction(.85)
def runsam(items,conds,out,tmax=170):
    """items: list of (key,img_rgb,{pid:box},{pid:mask bool},focal,meta)"""
    t0=time.time();est=common.load();print("load",time.time()-t0,flush=True);res={}
    for c,(lens,mk) in conds.items():
        t1=time.time();n=0
        for key,img,bx,ms,F in items:
            ids=list(bx);b=np.stack([bx[i] for i in ids]).astype(np.float32);kw={}
            if lens: kw["cam_int"]=torch.tensor([[[F,0,W/2],[0,F,H/2],[0,0,1]]],dtype=torch.float32)
            if mk: kw["masks"]=np.stack([ms[mk,i] for i in ids]).astype(np.uint8)
            with contextlib.redirect_stdout(io.StringIO()): o=est.process_one_image(img,bboxes=b,inference_type="body",**kw)
            for i,x in zip(ids,o):
                res[c,key,i]={k:x[v] for k,v in dict(kp3d="pred_keypoints_3d",cam_t="pred_cam_t",focal="focal_length",global_rot="global_rot",body_pose="body_pose_params",hand_pose="hand_pose_params",shape="shape_params",scale="scale_params",kp2d="pred_keypoints_2d").items()};n+=1
        print(c,n,"crops %.0f s"%(time.time()-t1),"peak GB %.1f"%(torch.cuda.max_memory_allocated()/1e9),flush=True)
        pickle.dump(res,open(out,"wb"))
        if time.time()-t0>tmax: print("time cap, stopping");break
