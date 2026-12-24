# SAM 3D Body: stage timing, batch size, precision, size; accuracy vs the 512 px / batch-2 baseline
from common import *
import cv2
from torchvision.transforms.functional import normalize
from sam_3d_body.data.utils.prepare_batch import prepare_batch
from sam_3d_body.utils import recursive_to
t=time.perf_counter(); est=load(); print("load s",time.perf_counter()-t)
M=est.model
tr=pickle.load(open(R+r"\out\yt_0vnOfawuQF4_5-13\cache_tracks.pkl","rb"))
FR=list(range(240,304)); imgs={}
cap=cv2.VideoCapture("v/tyson.mp4"); i=0
while i<=max(FR):
    ok,f=cap.read()
    if i in FR: imgs[i]=cv2.cvtColor(f,cv2.COLOR_BGR2RGB)
    i+=1
items=[(f,tr[t]["boxes"][list(tr[t]["frames"]).index(f)]) for f in FR for t in (10,9) if f in set(tr[t]["frames"])]
print("crops",len(items),"backbone dtype",M.backbone_dtype, next(M.backbone.parameters()).dtype, "dec", next(M.decoder.parameters()).dtype)
S=torch.cuda.synchronize
# ---------- baseline exactly as pipeline
def base(items):
    out=[]
    for f in sorted({a for a,_ in items}):
        bx=np.stack([b for a,b in items if a==f]).astype(np.float32)
        with contextlib.redirect_stdout(io.StringIO()): o=est.process_one_image(imgs[f],bboxes=bx,inference_type="body")
        out+=[(x["pred_keypoints_3d"],x["pred_cam_t"]) for x in o]
    return np.array([a for a,_ in out]),np.array([b for _,b in out])
base(items[:4]); S(); t=time.perf_counter(); kb,cb=base(items); S(); tb=time.perf_counter()-t
print(f"BASE batch=people per frame: {tb/len(items)*1000:.0f} ms/crop",flush=True)
# ---------- batched across frames, light crops
def crops(items):
    d=[]
    for f,b in items:
        x=est.transform(dict(img=imgs[f],bbox=b.astype(np.float32),bbox_format="xyxy",mask=np.zeros((1080,1920,1),np.uint8),mask_score=np.array(0.0,np.float32)))
        d.append(x)
    return d
from torch.utils.data import default_collate
def run(items,bs,size=512,interm=None,mhr=None):
    H,W=imgs[items[0][0]].shape[:2]; K=torch.tensor([[[ (H*H+W*W)**.5,0,W/2],[0,(H*H+W*W)**.5,H/2],[0,0,1]]]).float()
    ks,cs=[],[]; tp=0
    for a in range(0,len(items),bs):
        t=time.perf_counter(); d=crops(items[a:a+bs]); tp+=time.perf_counter()-t
        for x in d: x.pop("img_ori",None)
        b=default_collate([{k:v for k,v in x.items() if k in ("img","img_size","ori_img_size","bbox_center","bbox_scale","bbox","affine_trans","mask","mask_score")} for x in d])
        for k in b: b[k]=b[k].unsqueeze(0).float()
        b["mask"]=b["mask"].unsqueeze(2); b["person_valid"]=torch.ones((1,len(d))); b["cam_int"]=K.clone(); b["img_ori"]=[None]
        b={k:(v.cuda() if torch.is_tensor(v) else v) for k,v in b.items()}
        with torch.no_grad():
            M._initialize_batch(b); o=M.forward_step(b,decoder_type="body")["mhr"]
        ks.append(o["pred_keypoints_3d"].float().cpu().numpy()); cs.append(o["pred_cam_t"].float().cpu().numpy())
    S(); return np.concatenate(ks),np.concatenate(cs),tp
def cmp(k,c,n): 
    rel=lambda x:x-x[:,[9,10]].mean(1,keepdims=True)
    e=np.linalg.norm(rel(k)-rel(kb[:n]),axis=-1)*1000; return f"diff to baseline mm: body mean {e[:,:21].mean():.2f}, wrists {e[:,[41,62]].mean():.2f}, p95 {np.percentile(e[:,:21],95):.1f}, depth {np.abs(c[:,2]-cb[:n,2]).mean()*1000:.0f}"
from fastmhr import FastKP
import roma
h=M.head_pose
class SAMKP(FastKP):
    """per-crop shape, only keypoint + marker vertices"""
    def go(s,mp,shape):
        bs=s.m.character_torch.blend_shape
        if not hasattr(s,"sv45"): s.sv45=bs.shape_vectors[:,s.vi].clone(); s.b0=bs.base_shape[s.vi].clone()
        s.rest=s.b0[None]+torch.einsum("nvd,bn->bvd",s.sv45,shape)
        return s.from_params(mp,True)
from ma import landmarks as LMK
lt=LMK.load(); lmi=torch.tensor([lt[k]["vertex"] for k in lt],device="cuda")
fk=SAMKP(h,torch.zeros(45,device="cuda"),extra_vertices=lmi)
def slim(global_trans,global_rot,body_pose_params,hand_pose_params,scale_params,shape_params,expr_params=None,**k):
    with torch.autocast("cuda",enabled=False):
        mp=fk.model_params(global_rot.float(),body_pose_params.float(),hand_pose_params.float(),scale_params.float())
        kp,J,st,V,mp=fk.go(mp,shape_params.float())
    return V,kp,J,mp,roma.unitquat_to_rotmat(st[...,3:7])
n=len(items)
def rep(name,bs):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); run(items[:bs],bs)
    t=time.perf_counter(); k,c,tp=run(items,bs); dt=time.perf_counter()-t
    print(f"{name} batch {bs}: {dt/n*1000:.0f} ms/crop (CPU crop {tp/n*1000:.0f}), peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB; {cmp(k,c,n)}",flush=True)
rep("full MHR",16)
h.mhr_forward=slim; rep("+ slim MHR",16)
fd=M.decoder.forward
def ac(*a,**k):
    with torch.autocast("cuda",dtype=torch.bfloat16): return fd(*a,**k)
M.decoder.forward=ac; rep("+ decoder bf16",16)
print([type(x).__name__ for x in est.transform.transforms],[getattr(x,"input_size",None) for x in est.transform.transforms],M.cfg.MODEL.IMAGE_SIZE)
def setsize(z):
    for tt in est.transform.transforms:
        if hasattr(tt,"input_size"): tt.input_size=np.array([z,z]) if isinstance(tt.input_size,np.ndarray) else (z,z)
    M.cfg.defrost(); M.cfg.MODEL.IMAGE_SIZE=[z,z]; M.cfg.freeze()
for z in (448,384,256):
    try: setsize(z); rep(f"+ size {z}",16)
    except Exception as e:
        import traceback; traceback.print_exc(limit=4); print(z,"failed",str(e)[:200])
