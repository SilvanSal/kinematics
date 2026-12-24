from samrun import *
M=pickle.load(open("synth2.pkl","rb"));items=[];part=sys.argv[1]
for f,o in M.items():
    img=cv2.cvtColor(cv2.imdecode(o["img"],1),cv2.COLOR_BGR2RGB);bx={t:o["box",t] for t in(10,9)}
    items.append((f,img,bx,{**{("m",t):o["mesh"]==t for t in(10,9)},**{("w",t):o["mesh"]==19-t for t in(10,9)}},cam(f)[1]))
print(len(items),"frames")
if part=="1":
    from ultralytics import YOLO
    m=YOLO(R+r"\models\yolo11m-pose.pt");Y={};t=time.time()
    for f,img,bx,_,_ in items:
        o={}
        for z in (640,1280,1920):
            r=m.predict(img[...,::-1],verbose=False,imgsz=z,conf=.1,device=0)[0];o[z]=(r.boxes.xyxy.cpu().numpy(),r.keypoints.data.cpu().numpy())
        for t in bx:      # one zoomed crop per fighter
            x1,y1,x2,y2=bx[t];cx,cy,s=(x1+x2)/2,(y1+y2)/2,max(x2-x1,y2-y1)*1.25;A=np.array([[640/s,0,320-cx*640/s],[0,640/s,320-cy*640/s]])
            r=m.predict(cv2.warpAffine(img[...,::-1],A,(640,640),flags=cv2.INTER_AREA),verbose=False,imgsz=640,conf=.1,device=0)[0];kk=r.keypoints.data.cpu().numpy().copy();kk[...,:2]=(kk[...,:2]-A[:,2])*s/640;o["crop",t]=(r.boxes.xyxy.cpu().numpy(),kk)
        Y[f]=o
    pickle.dump(Y,open("yolo_syn2.pkl","wb"));print("yolo s",time.time()-t);del m;torch.cuda.empty_cache()
    runsam(items,{"A":(0,None),"B":(1,None)},"sam2_syn1.pkl")
else:
    runsam(items,{"D":(1,"m")},"sam2_syn2.pkl");runsam([x for x in items if x[0] in range(160,174)],{"E":(1,"w")},"sam_syn3.pkl")
