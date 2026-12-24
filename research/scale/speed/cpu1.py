# CPU-only: decode, seek, canvas mask, camera passes, crowd-size effect
import sys,time,pickle,cv2,numpy as np
sys.path.insert(0,r"C:\Users\Admin\Documents\Programming\Movement_Analysis")
sys.dont_write_bytecode=True
from ma import ring,video,contact
S=r"C:\Users\Admin\AppData\Local\Temp\claude\722ff2835c63afbc\cf5ffe96-e50c-413f-be87-a6e7abdddc0e\scratchpad\speed"
v=S+r"\v\ali.mp4"
def T(name,f,n):
    t=time.perf_counter(); r=f(); dt=time.perf_counter()-t; print(f"{name}: {dt:.2f}s for {n} -> {dt/n*1000:.2f} ms each",flush=True); return r
def dec(accel=None,n=600):
    c=cv2.VideoCapture(v) if accel is None else cv2.VideoCapture(v,cv2.CAP_FFMPEG,[cv2.CAP_PROP_HW_ACCELERATION,accel])
    print("  hw",c.get(cv2.CAP_PROP_HW_ACCELERATION))
    for _ in range(n): c.read()
T("sequential decode 1080p (default)",lambda:dec(),600)
T("sequential decode 1080p (no hw)",lambda:dec(cv2.VIDEO_ACCELERATION_NONE),600)
T("sequential decode 1080p (d3d11)",lambda:dec(cv2.VIDEO_ACCELERATION_D3D11),600)
c=cv2.VideoCapture(v)
def seek(fr):
    for f in fr: c.set(cv2.CAP_PROP_POS_FRAMES,f); c.read()
T("seek+read every 4th",lambda:seek(range(200,440,4)),60)
T("seek+read every 15th",lambda:seek(range(200,1100,15)),60)
c.set(1,300); ok,im=c.read()
T("canvas_mask 1080p",lambda:[ring.canvas_mask(im,np.array([100.,80,150])) for _ in range(10)],10)
sm=cv2.resize(im,(640,360))
T("canvas_mask 360p",lambda:[ring.canvas_mask(sm,np.array([100.,80,150])) for _ in range(30)],30)
tr=pickle.load(open(r"C:\Users\Admin\Documents\Programming\Movement_Analysis\out\yt_isLkzN3d7rA\cache_tracks.pkl","rb"))
bb={}
for t in tr.values():
    for f,b in zip(t["frames"],t["boxes"]): bb.setdefault(int(f),[]).append(b)
T("background_transforms",lambda:contact.background_transforms(v,range(1,400),bb),400)
T("_camera_motion",lambda:video._camera_motion(v,[(0,399)],bb),400)
