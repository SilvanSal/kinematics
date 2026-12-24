from core import *
import cv2
from ma import ring as RG,camcomp
FX={d["t"]:d for d in pickle.load(open(S+"/"+os.environ.get("FIT","fit_full.pkl"),"rb"))}
cm=dict(np.load(D+"camera.npz"));rg=json.load(open(D+"ring.json"));M,o=RG.world_matrix(rg,cm);ws=rg["world_scale"]
sk={10:np.load(D+"skeleton_athlete.npz",allow_pickle=True),9:np.load(D+"skeleton_opponent.npz",allow_pickle=True)}
BN=[(5,6),(9,10),(5,7),(7,62),(62,51),(6,8),(8,41),(41,30),(5,9),(6,10),(9,11),(11,13),(13,17),(17,15),(10,12),(12,14),(14,20),(20,18),(0,69),(69,5),(69,6)]
def oldp(X,f):
    q=((X-o)@M)*camcomp.TO_UP;q=q@cm["R"][f];F=rg["focal"]*cm["zoom"][f];return np.stack([960+F*q[:,0]/q[:,2],540+F*q[:,1]/q[:,2]],1)
def draw(im,uv,col,th=4):
    for a,b in BN:
        p,q=uv[a],uv[b]
        if np.isfinite([p,q]).all(): cv2.line(im,tuple(int(v) for v in np.clip(p,-9e3,9e3)),tuple(int(v) for v in np.clip(q,-9e3,9e3)),col,th,cv2.LINE_AA)
def grab(fs):
    v=cv2.VideoCapture(D+"video.mp4");out={};f=-1
    while len(out)<len(fs):
        ok,im=v.read();f+=1
        if not ok:break
        if f in fs: out[f]=im
    return out
if __name__=="__main__":
    fs=[132,264,284,296,373,402];G=grab(fs);rows=[]
    for f in fs:
        a=G[f].copy();b=G[f].copy();xs=[]
        for t,c in((10,(60,60,255)),(9,(60,255,60))):
            s=sk[t];i=np.where(s["frames"].astype(int)==f)[0]
            if len(i): draw(a,oldp(s["xyz"][i[0]],f),c)
            d=FX[t]
            if f in d["fr"]: uv=project(d["X"][d["fr"].index(f)],f);draw(b,uv,c);xs.append(uv)
        z=np.concatenate(xs);cx=np.clip(z[:,0].mean(),640,1280);x0=int(cx-640);
        for m,l in((a,"TODAY"),(b,"JOINT FIT")): cv2.putText(m,f"{l} f{f}",(x0+20,70),0,2,(255,255,255),5)
        rows.append(np.hstack([a[:,x0:x0+1280],b[:,x0:x0+1280]]))
    rows=[cv2.resize(r,None,fx=.42,fy=.42,interpolation=cv2.INTER_AREA) for r in rows];cv2.imwrite(os.environ.get("OUT","today_vs_fit.jpg"),np.vstack([np.hstack(rows[i:i+2]) for i in (0,2,4)]),[1,90])
