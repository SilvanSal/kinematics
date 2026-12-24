import sys,time,cv2,numpy as np,torch
sys.dont_write_bytecode=True
from ultralytics import YOLO
W=r"C:\Users\Admin\Documents\Programming\Movement_Analysis\models\yolo11m-pose.pt"
v="v/tyson.mp4"; N=240
m=YOLO(W)
def full():
    t=time.perf_counter(); n=0
    for r in m.track(source=v,stream=True,persist=True,tracker="bytetrack.yaml",conf=.35,verbose=False):
        n+=1
        if n>=N: break
    return (time.perf_counter()-t)/n*1000
full_ms=full(); print("pipeline track call: ms/frame",round(full_ms,1))
r=None
cap=cv2.VideoCapture(v); fr=[cap.read()[1] for _ in range(N)]
base=[m.predict(f,conf=.35,verbose=False)[0] for f in fr[:120]]
print("speed split of one call",base[-1].speed)
def rep(name,bs,**k):
    m.predict(fr[:bs],conf=.35,verbose=False,**k); t=time.perf_counter(); o=[]
    for a in range(0,120,bs): o+=m.predict(fr[a:a+bs],conf=.35,verbose=False,batch=bs,**k)
    dt=(time.perf_counter()-t)/120*1000
    # match two largest people
    d=[];miss=0
    for x,y in zip(base,o):
        bx=x.boxes.xyxy.cpu().numpy(); by=y.boxes.xyxy.cpu().numpy(); kx=x.keypoints.data.cpu().numpy(); ky=y.keypoints.data.cpu().numpy()
        big=np.argsort(-(bx[:,2]-bx[:,0])*(bx[:,3]-bx[:,1]))[:2]
        for i in big:
            if not len(by): miss+=1; continue
            j=np.abs(by-bx[i]).sum(1).argmin()
            if np.abs(by[j]-bx[i]).max()>80: miss+=1; continue
            ok=kx[i,:,2]>.5; d+=list(np.linalg.norm(kx[i,ok,:2]-ky[j,ok,:2],axis=1))
    print(f"{name}: {dt:.1f} ms/frame; vs single full: median {np.median(d):.1f}px p95 {np.percentile(d,95):.1f}px, missed {miss}/240",flush=True)
rep("batch 1",1); rep("batch 16",16); rep("batch 16 half",16,half=True); rep("batch 32 half",32,half=True); rep("batch 16 half 480px",16,half=True,imgsz=480)
