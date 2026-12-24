"""textured fighters: per-vertex colour from many frames (fit_fullS1 bodies)"""
from body import *
from rast import raster
from floor import kpd
import cv2
torch.set_num_threads(6)
h=Head();fc=h.faces.numpy()
def verts(d,ix):
    from fit import rv
    T=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32);n=len(ix)
    Rm=rv(T(d["dr"][ix]))@T(d["R0"][ix]);g=roma.rotmat_to_euler("ZYX",Rm)
    with torch.no_grad(): v=full_verts(h,g,T(d["pose0"][ix]+d["dp"][ix]),T(d["hand"][ix]),T(d["sc0"]+d["ds"]).expand(n,-1),T(d["shp"])[None].expand(n,-1)).numpy()*d["k"]
    return v+d["T"][ix][:,None]
def camz(X,f): Rm,F,c=cam(f);q=(X-c)@Rm.T;return np.stack([W/2+F*q[:,0]/q[:,2],H/2+F*q[:,1]/q[:,2]],1),q[:,2]
if __name__=="__main__":
    FXx={d["t"]:d for d in pickle.load(open(sys.argv[1],"rb"))};fs=[f for f in range(66,340,8)];vid=cv2.VideoCapture(D+"video.mp4");im={};f=-1
    while f<342:
        ok,x=vid.read();f+=1
        if f in fs: im[f]=x
    V={t:dict(zip([f for f in fs if f in d["fr"]],verts(d,[d["fr"].index(f) for f in fs if f in d["fr"]]))) for t,d in FXx.items()}
    col={}
    for t in(10,9):
        S_=[];
        for f in fs:
            if f not in V[t]: continue
            uv,z=camz(V[t][f],f);dm,_=raster(uv,z,fc,(H,W))
            if f in V[19-t]: u2,z2=camz(V[19-t][f],f);d2,_=raster(u2,z2,fc,(H,W))
            else: d2=np.full((H,W),1e9,np.float32)
            ui=np.clip(uv.round().astype(int),0,[W-1,H-1]);vis=(z<dm[ui[:,1],ui[:,0]]+.012)&(z<d2[ui[:,1],ui[:,0]])&(uv[:,0]>2)&(uv[:,0]<W-3)&(uv[:,1]>2)&(uv[:,1]<H-3)
            if 100<f<330: vis&=~((uv[:,1]>850)&(uv[:,0]>780)&(uv[:,0]<1180))
            c=cv2.GaussianBlur(im[f],(5,5),0)[ui[:,1],ui[:,0]].astype(np.float32);c[~vis]=np.nan;S_.append(c)
        S_=np.stack(S_);
        with np.errstate(all="ignore"): c=np.nanmedian(S_,0)
        ok=np.isfinite(c[:,0]);print(t,"vertices coloured",ok.mean())
        from scipy.spatial import cKDTree
        rest=full_verts(h,torch.zeros(1,3),torch.zeros(1,133),torch.zeros(1,108),torch.zeros(1,28),torch.zeros(1,45))[0].numpy()
        mir=rest*[-1,1,1];tr_=cKDTree(rest[ok]);_,j=tr_.query(rest[~ok]);_,jm=cKDTree(rest).query(mir[~ok])
        c2=c.copy();fill=c[ok][j];mm=c[jm];use=np.isfinite(mm[:,0]);fill[use]=mm[use];c2[~ok]=fill;col[t]=c2
    np.savez("tex.npz",c10=col[10],c9=col[9])
