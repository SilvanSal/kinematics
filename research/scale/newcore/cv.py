"""prior measured on one rendered clip, tested on the other"""
from syn_test import *
torch.set_num_threads(int(os.environ.get("NT","6"))); e=np.load(HERE+"/pose_err.npy"); me=1 if "syn2" in os.environ.get("SYN","") else 2; o=0 if me==1 else 2; me_name=os.environ.get("SYN","syn_in")
if "syn2" in me_name: sg,mu=e[0],e[1]
else: sg,mu=e[2],e[3]
sg=np.sqrt(sg**2+.03**2); B=dict(sam2d=2.,awr=250.,hip=0.,d2w=.2,p3=.3,pose=3.,rot=3.); show(me_name+" start",ShotFit(data("B"),C,60.,mhr,H,dev,dt).points(ShotFit(data("B"),C,60.,mhr,H,dev,dt).x,torch.zeros(2,28)).view(len(g),2,25,3).transpose(0,1).numpy())
for n,p,m,pi,w in json.loads(sys.argv[1]):
    D=[init.from_sam(z["raw"]["B",t],z["kp"][t],g,*cam[:3],cam[3],(1920,1080),HT[t],mhr,H,pitch=np.radians(pi)) for t in T]
    if p:
        for d in D: d["prior"]=(sg*p,mu*m)
    s=ShotFit(D,C,60.,mhr,H,dev,dt,w={**B,**w}).run(); X=s.points(s.x,s.sc).view(len(g),2,25,3).transpose(0,1).numpy(); show(f"{n} {s.seconds:.0f}s",X); show("    in ring",X,False)
