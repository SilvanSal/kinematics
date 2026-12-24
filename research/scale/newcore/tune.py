"""random then local search of the loss weights against the known truth; best list -> tune.json"""
from syn_test import *
import time
t0=time.time(); LIM=float(sys.argv[1]); rng=np.random.default_rng(int(sys.argv[2])); D=data("B"); s=ShotFit(D,C,60.,mhr,H,dev,dt,w=dict(sam2d=1.))
base=dict(sam2d=2.,d2w=.2,hip=.01,p3=.3,dep=.1,pose=3.,rot=3.,pv=.02,acc=1.,awr=250.,floor=1.,still=1.,scale=1.); F_=HERE+"/tune.json"; log=json.load(open(F_)) if os.path.exists(F_) else []
def run(w):
    s=ShotFit(D,C,60.,mhr,H,dev,dt,w=w); s.run(gnc=(16.,1.),tol=1e-3); X=s.points(s.x,s.sc).view(len(g),2,25,3).transpose(0,1).cpu().numpy(); o=[]
    for rel in (1,0): q=lambda v:v-v[:,:,[9,10]].mean(2,keepdims=True) if rel else v; e=np.linalg.norm(q(X)-q(Tr),axis=-1)[:,ob]*100; o.append(float(np.mean([e[:,:,j].mean() for k,j in GR.items() if k!="pelvis"])))
    return o
def score(o): return o[0]+.15*o[1]
if not log: log.append((base,run(base)))
while time.time()-t0<LIM:
    b=min(log,key=lambda l:score(l[1])); wide=len(log)<45; ref=base if wide else sorted(log,key=lambda l:score(l[1]))[rng.integers(3)][0]
    w={k:float(v*np.exp(rng.normal(0,1.2 if wide else .5)*(rng.random()<(.7 if wide else .4)))) for k,v in ref.items()}; w["dep"]=float(np.clip(w["dep"],.03,.4))
    try: log.append((w,run(w)))
    except Exception as e: print(e)
json.dump(log,open(F_,"w")); 
for w,o in sorted(log,key=lambda l:score(l[1]))[:6]: print(np.round(o,2),{k:float(f"{v:.2g}") for k,v in w.items()})
print(len(log),"base",log[0][1])
