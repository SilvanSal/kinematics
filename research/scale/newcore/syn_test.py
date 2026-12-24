"""new core against known truth: rendered fight pictures (precision agent), real SAM and YOLO errors.  python syn_test.py '[["B",{"sam2d":2}],...]'"""
from tyson import *
import json
dev,dt=os.environ.get("DEV","cuda"),torch.float32; z=pickle.load(open(HERE+"/"+os.environ.get("SYN","syn_in.pkl"),"rb")); g=z["grid"]; mhr,H=models(); cam=(z["f"],z["R"],z["C"],np.array([960.,540.])); C=Camera(*cam,dev,dt); T=(10,9); ob=np.array([int(f) in z["truth"][10] for f in g]); KB=[*range(21),41,62,30,51]
Tr=np.stack([[z["truth"][t][int(f)][KB] if o else np.zeros((25,3)) for f,o in zip(g,ob)] for t in T]); touch=np.array([bool(z["touch"].get(int(f),0)) for f in g])
GR={"pelvis":[9,10],"head":[0,3,4],"shoulder":[5,6],"elbow":[7,8],"wrist":[21,22],"fist":[23,24],"knee":[11,12],"foot":[15,17,18,20]}
def show(n,X,rel=True,sel=None):
    m=ob if sel is None else ob&sel; q=lambda v:v-v[:,:,[9,10]].mean(2,keepdims=True) if rel else v; E=np.einsum("nij,ankj->anki",z["R"],q(X)-q(Tr))[:,m]*100; o=[];a=[]
    for k,j in GR.items(): e=E[:,:,j]; o.append(f"{k} {np.linalg.norm(e[...,:2],axis=-1).mean():.1f}/{abs(e[...,2]).mean():.1f}"); a.append(np.linalg.norm(e,axis=-1).mean())
    print(f"{n:44s} all {np.mean(a[1:] if rel else a):4.1f} | "+" ".join(o),flush=True); return E
def data(c,mod=None): return [init.from_sam(z["raw"][c,t],z["kp"][t],g,*cam[:3],cam[3],(1920,1080),HT[t],mhr,H) for t in T]
def oracle(D,s,rng):
    for a,d in enumerate(D):
        q=np.einsum("nij,nkj->nki",z["R"],Tr[a][:,COCO]-z["C"]); uv=960*np.array([1,0])+540*np.array([0,1])+z["f"][:,None,None]*q[...,:2]/np.where(ob[:,None,None],q[...,2:],1); d["kp"]=np.concatenate([uv+rng.normal(0,s,uv.shape)*z["f"][:,None,None]/40.8,np.repeat(ob[:,None,None],17,1)*1.],-1)
    return D
if __name__=="__main__":
    first=True
    for c,w,*r in json.loads(sys.argv[1]):
        D=data(c)
        if r: D=oracle(D,r[0],np.random.default_rng(1))
        s=ShotFit(D,C,60.,mhr,H,dev,dt,w=w)
        if first: show("start",s.points(s.x,s.sc).view(len(g),2,25,3).transpose(0,1).cpu().numpy()); s.run(iters=1); s=ShotFit(D,C,60.,mhr,H,dev,dt,w=w); first=False
        s.run(gnc=(16.,1.),tol=1e-3); R_=s.result(); X=R_["X"].cpu().numpy(); n=f"{c} {json.dumps(w).replace(chr(34),'')} {r or ''} {s.seconds:.1f}s"
        E=show(n,X); show("    in ring",X,False)
        if "-v" in sys.argv: show("    touching",X,sel=touch); show("    apart",X,sel=~touch); A=np.einsum("nij,ankj->anki",z["R"],X-Tr)[:,ob]; q=abs(A)/R_["sigma"].cpu().numpy()[:,ob]; print("    error/sigma 68%: body",np.percentile(q[:,:,:21],68,axis=(0,1,2)).round(2),"hands",np.percentile(q[:,:,21:],68,axis=(0,1,2)).round(2)); print("    scale",s.sc.abs().max(1)[0].tolist(),s.parts)
