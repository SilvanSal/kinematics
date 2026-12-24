from fit import *
from an_syn_2 import show,TR,TOUCH
torch.set_num_threads(int(os.environ.get("NT","5")));h=Head()
S_={}
for i in(1,): S_.update(pickle.load(open(f"sam2_syn{i}.pkl","rb")))
Y=pickle.load(open("yolo_syn2.pkl","rb"));fs=sorted(Y)
CFG=dict(base=dict(c="B",w=dict(sam2d=.5,awr=250)),
 priorA=dict(c="A",w=dict(sam2d=.5,awr=250)),
 priorAnofix=dict(c="A",fix=False,w=dict(sam2d=.5,awr=250)),
 outline=dict(c="D",w=dict(sam2d=.5,awr=250)),
 yoloonly=dict(c="B",w=dict(sam2d=0,awr=250)),
 nofloor=dict(c="B",w=dict(sam2d=.5,awr=250,floor=0,still=0)),
 nopen=dict(c="B",w=dict(sam2d=.5,awr=250,pen=0)),
 weakprior=dict(c="B",w=dict(sam2d=.5,awr=250,p3=.02)),
 strongprior=dict(c="B",w=dict(sam2d=.5,awr=250,p3=.5)),
 oracle2d=dict(c="B",orc=.01,w=dict(sam2d=0,awr=250,s2d=.01)),
 truebody=dict(c="B",tb=1,w=dict(sam2d=.5,awr=250)),
 best=dict(c="D",orc=.01,tb=1,w=dict(sam2d=0,awr=250,s2d=.01)),
 nohip=dict(c="B",w=dict(sam2d=2.,awr=250,hip=0)),
 lowyolo=dict(c="B",w=dict(sam2d=2.,awr=250,hip=0,d2w=.2)),
 noyolo=dict(c="B",w=dict(sam2d=2.,awr=250,d2w=0)),
 det2=dict(c="B",orc=.02,w=dict(sam2d=0,awr=250,s2d=.02)),
 det3=dict(c="B",orc=.03,w=dict(sam2d=0.,awr=250,s2d=.03)),
 tuned=dict(c="B",w=dict(sam2d=2.,awr=250,hip=0,d2w=.2,p3=.05)),
 samweight2=dict(c="B",w=dict(sam2d=2.,awr=250)))
def run(name,iters=220):
    c=CFG[name];P=[];rng=np.random.default_rng(1);FXx={d["t"]:d for d in pickle.load(open("truth2.pkl","rb"))}
    for t,ht in((10,1.816),(9,1.88)):
        fr=[f for f in fs if (c["c"],f,t) in S_];L=[S_[c["c"],f,t] for f in fr];r={k:np.array([np.asarray(l[k]) for l in L]) for k in L[0]}
        o=[]
        for f in fr:
            uv=project(TR[t][f][COCO],f)
            if "orc" in c: q=np.c_[uv+rng.normal(0,c["orc"]*cam(f)[1]/40.8,uv.shape),np.ones(17)]
            else:
                bx,kk=Y[f][640];b=S_box[f,t];iou=[ (max(0,min(b[2],x[2])-max(b[0],x[0]))*max(0,min(b[3],x[3])-max(b[1],x[1])))/((b[2]-b[0])*(b[3]-b[1])+(x[2]-x[0])*(x[3]-x[1])-max(0,min(b[2],x[2])-max(b[0],x[0]))*max(0,min(b[3],x[3])-max(b[1],x[1]))) for x in bx]
                q=kk[int(np.argmax(iou))].copy() if len(iou) and max(iou)>.4 else np.zeros((17,3))
                q[:,2]=np.where(q[:,2]>.35,q[:,2]**2,0);q[:,2]*=(q[:,1]<1068)
            o.append(q)
        d=FXx[t];body=(T32(d["shp"]),T32(d["sc0"]+d["ds"]),d["k"]) if c.get("tb") else None
        p=Person(h,r,fr,np.array(o),ht,cam,rayfix=c.get("fix",True),body=body);p.t=t;P.append(p)
    with torch.no_grad(): X0=[p.fwd()[1].numpy() for p in P]
    w=dict(c["w"]);w["scale"]=0 if c.get("tb") else 1
    X=fit(P,w=w,iters=iters,log=False);return P,X0,X
from an_syn_2 import SY;S_box={(f,t):SY[f]["box",t] for f in SY for t in(10,9)}
if __name__=="__main__":
    for n in sys.argv[1:]:
        P,X0,X=run(n)
        for lab,XX in(("start",X0),("FIT",X)):
            if lab=="start" and n not in("base",): continue
            D_={(f,p.t):x[i] for p,x in zip(P,XX) for i,f in enumerate(p.fr)}
            show(f"{n} {lab} body",D_);show(f"{n} {lab} IN RING",D_,rel=False)
            if lab=="FIT" and n in("base","best"): show(n+" touching",D_,sel=lambda f,t:TOUCH[f]);show(n+" apart",D_,sel=lambda f,t:not TOUCH[f])
        pickle.dump([(p.t,p.fr,x) for p,x in zip(P,X)],open(f"syn2_{n}.pkl","wb"))
        if n in("base","nopen"): print("   overlap",overlap(X[0],P[0].fr,X[1],P[1].fr)[:2])
