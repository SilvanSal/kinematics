"""rendered fight frames with exactly known bodies: real background, real textures, true camera, motion blur"""
from tex import *
import plate,cv2
from concurrent.futures import ThreadPoolExecutor
def interp(X,fr,f):   # vertices at fractional frame
    return X
if __name__=="__main__":
    FXx={d["t"]:d for d in pickle.load(open(sys.argv[1],"rb"))};tx=np.load("tex.npz");im,bx=plate.load();fs=list(range(122,136))+list(range(160,174))+list(range(230,272))+list(range(278,299));need=sorted(set(fs)|{f+1 for f in fs})
    V={t:dict(zip(need,verts(d,[d["fr"].index(f) for f in need]))) for t,d in FXx.items()};SUB=5;SHUT=float(sys.argv[2]) if len(sys.argv)>2 else 1.0
    ft=torch.as_tensor(fc.astype(np.int64))
    def one(f):
        torch.set_num_threads(2)
        bg=plate.plate(f,im,bx,1)[0].astype(np.float32);acc=np.zeros((H,W,3),np.float32);o={}
        for s in range(SUB):
            a=(s/(SUB-1)-.5)*SHUT if SUB>1 else 0;fa=f if a>=0 else f-1;fa=fa if fa in V[10] and fa+1 in V[10] else f;u=f+a-fa
            Vs=[];Fs=[];Cs=[];off=0
            for t in(10,9):
                v=V[t][fa]+u*(V[t][fa+1]-V[t][fa]);uv,z=camz(v,f);
                Vs.append((uv,z));Fs.append(fc+off);off+=len(v);Cs.append(tx[f"c{t}"])
            uv=np.concatenate([x[0] for x in Vs]);z=np.concatenate([x[1] for x in Vs]);Fa=np.concatenate(Fs);dm,I=raster(uv,z,Fa,(H,W));Ca=np.concatenate(Cs);fr_=bg.copy();m=I>=0
            y,x=np.nonzero(m);tri=Fa[I[m]];p=np.stack([x,y],1).astype(np.float32);A,B,C_=uv[tri[:,0]],uv[tri[:,1]],uv[tri[:,2]];de=(B[:,0]-A[:,0])*(C_[:,1]-A[:,1])-(B[:,1]-A[:,1])*(C_[:,0]-A[:,0]);w1=((p[:,0]-A[:,0])*(C_[:,1]-A[:,1])-(p[:,1]-A[:,1])*(C_[:,0]-A[:,0]))/de;w2=((B[:,0]-A[:,0])*(p[:,1]-A[:,1])-(B[:,1]-A[:,1])*(p[:,0]-A[:,0]))/de
            fr_[m]=Ca[tri[:,0]]*(1-w1-w2)[:,None]+Ca[tri[:,1]]*w1[:,None]+Ca[tri[:,2]]*w2[:,None];acc+=fr_
            if s==SUB//2:
                lab=np.zeros((H,W),np.uint8);lab[m]=np.where(I[m]<len(fc),10,9);o["mesh"]=lab
                for t,(uvt,_) in zip((10,9),Vs):
                    b=np.r_[uvt.min(0),uvt.max(0)];b=np.clip(b,0,[W-1,H-1,W-1,H-1]);o["box",t]=b
        g=acc/SUB;g=cv2.GaussianBlur(g,(3,3),0)+np.random.default_rng(f).normal(0,3,(H,W,1));o["img"]=cv2.imencode(".jpg",np.clip(g,0,255).astype(np.uint8),[1,92])[1];return f,o
    import time;t0=time.time()
    with ThreadPoolExecutor(8) as ex: out=dict(ex.map(one,fs))
    print("render s",time.time()-t0);tag=sys.argv[3] if len(sys.argv)>3 else "";pickle.dump(out,open(f"synth{tag}.pkl","wb"))
    ti=[cv2.resize(cv2.imdecode(out[f]["img"],1),(960,540)) for f in(130,264,284,298)];cv2.imwrite(f"synth{tag}.jpg",np.vstack([np.hstack(ti[:2]),np.hstack(ti[2:])]))
