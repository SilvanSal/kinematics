from body import *
from floor import *
from rast import raster
import cv2,time,mediapipe as mp
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(6)
h=Head();rf=refined();fc=h.faces.numpy();T=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32)
FR=list(range(60,480,6));kb={t:kpd(t) for t in(10,9)}
pts={}
for t in(10,9):
    s=rf[t];fit=s["fit"];ix={int(f):i for i,f in enumerate(s["frames"])};use=[f for f in FR if f in ix];i=[ix[f] for f in use]
    v=full_verts(h,T(fit["global_rot"][i]),T(fit["body_pose"][i]),T(fit["hand_pose"][i]),T(fit["scale"])[None].repeat(len(i),1),T(fit["shape"])[None].repeat(len(i),1)).numpy()*fit["height_k"]*[1,-1,-1]
    X=v+np.asarray(s["cam_t"])[i][:,None]
    # check against stored keypoints projection
    Fo=float(np.ravel(s["focal"])[0]);uv=np.stack([W/2+Fo*X[...,0]/X[...,2],H/2+Fo*X[...,1]/X[...,2]],-1)
    for j,f in enumerate(use):
        kp=s["kp3d_cam"][i[j]];K=kb[t][0].get(f)
        zc=-cast(K[[15,16],:2],f,.09)[:,2].mean() if K is not None and K[[15,16],2].min()>.4 else None
        pts.setdefault(f,{})[t]=(uv[j],X[j,:,2]-kp[[9,10],2].mean(),zc)
BaseO=mp.tasks.BaseOptions;V=mp.tasks.vision
lm=V.PoseLandmarker.create_from_options(V.PoseLandmarkerOptions(base_options=BaseO(model_asset_path=R+"/models/pose_landmarker_heavy.task"),output_segmentation_masks=True,num_poses=1))
cap=cv2.VideoCapture(D+"video.mp4");out={};f=-1;tiles=[];last={10:None,9:None}
while True:
    ok,im=cap.read();f+=1
    if not ok:break
    if f not in FR: continue
    o={"img":cv2.imencode(".jpg",im,[1,97])[1]};lab=np.zeros((H,W),np.uint8);dm=np.full((H,W),1e9,np.float32)
    zs={t:pts[f][t][2] for t in pts.get(f,{})}
    for t in zs: last[t]=zs[t] if zs[t] is not None else last[t]
    for t in zs:
        uv,z,_=pts[f][t];d,_i=raster(uv,z+40+(last[t] or 0),fc,(H,W));m=d<dm;lab[m&(d<1e8)]=t;dm=np.minimum(d,dm);o["full",t]=np.packbits(d<1e8)
    o["mesh"]=lab
    for t in zs:
        b=kb[t][1].get(f)
        if b is None: continue
        x1,y1,x2,y2=b;pw,ph=.12*(x2-x1),.08*(y2-y1);x1,y1,x2,y2=[int(v) for v in(max(0,x1-pw),max(0,y1-ph),min(W,x2+pw),min(H,y2+ph))]
        r=lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im[y1:y2,x1:x2],cv2.COLOR_BGR2RGB).copy()))
        if r.segmentation_masks:
            m=np.zeros((H,W),bool);m[y1:y2,x1:x2]=np.squeeze(r.segmentation_masks[0].numpy_view())>.5
            oth=(lab!=0)&(lab!=t)
            o["mp",t]=np.packbits(m);o["mpx",t]=np.packbits(m&~oth)
        o["box",t]=b
    out[f]=o
    if f in(90,132,180,210,264,282,294,330,372,402,432,468):
        a=im.copy()
        for t,c in((10,(0,0,255)),(9,(0,255,0))):
            m=(lab==t).astype(np.uint8);cs,_=cv2.findContours(m,0,1);cv2.drawContours(a,cs,-1,c,3)
            if("mpx",t) in o:
                m=np.unpackbits(o["mp",t])[:H*W].reshape(H,W);cs,_=cv2.findContours(m,0,1);cv2.drawContours(a,cs,-1,(255,200,0) if t==10 else (255,0,255),2)
        cv2.putText(a,str(f),(30,70),0,2,(255,255,255),5);tiles.append(cv2.resize(a,(640,360)))
pickle.dump(out,open("masks.pkl","wb"));cv2.imwrite("masks.jpg",np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles)//3*3,3)]))
