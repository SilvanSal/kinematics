"""reads the precision agent's rendered test (known truth; real SAM + YOLO runs on the pictures) and writes syn2_in.pkl"""
import sys,os,pickle; OUT=os.path.dirname(os.path.abspath(__file__))+"/syn2_in.pkl"; P=os.path.abspath(os.path.dirname(os.path.abspath(__file__))+"/../../precision"); os.chdir(P); sys.path[:0]=[P]
sys.argv=["x"]; from an_syn_2 import *; from floor import cam
S_={}
for i in (1,): S_.update(pickle.load(open(f"sam2_syn{i}.pkl","rb")))
Y=pickle.load(open("yolo_syn2.pkl","rb")); fs=sorted(Y); g=np.arange(min(fs),max(fs)+1); raw={};kp={};truth={}
for t in (10,9):
    for cc in "AB":
        fr=[f for f in fs if (cc,f,t) in S_]; L=[S_[cc,f,t] for f in fr]; r={k:np.array([np.asarray(l[k]) for l in L]) for k in L[0] if np.asarray(L[0][k]).dtype!=object}; r["frames"]=np.array(fr); raw[cc,t]=r
    kp[t]={}; truth[t]={f:TR[t][f] for f in fs}
    for f in fs:
        bx,kk=Y[f][640]; b=SY[f]["box",t]; q=np.zeros((17,3)); iou=[]
        for x in bx: I=max(0,min(b[2],x[2])-max(b[0],x[0]))*max(0,min(b[3],x[3])-max(b[1],x[1])); iou.append(I/((b[2]-b[0])*(b[3]-b[1])+(x[2]-x[0])*(x[3]-x[1])-I))
        if len(iou) and max(iou)>.4: q=np.array(kk[int(np.argmax(iou))],float).copy()
        kp[t][f]=q
c=[cam(int(f)) for f in g]; pickle.dump(dict(grid=g,R=np.array([x[0] for x in c]),f=np.array([float(x[1]) for x in c]),C=np.asarray(c[0][2]),raw=raw,kp=kp,truth=truth,touch=TOUCH),open(OUT,"wb")); print(len(fs),g[0],g[-1],{k:v["kp3d"].shape for k,v in raw.items()})
