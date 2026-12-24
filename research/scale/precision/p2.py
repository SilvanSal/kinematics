s=open("sam_syn.py").read()
a=s.index("    for f,img,bx,_,_ in items:");b=s.index("    pickle.dump(Y")
s=s[:a]+'''    for f,img,bx,_,_ in items:
        o={}
        for z in (640,1280,1920):
            r=m.predict(img[...,::-1],verbose=False,imgsz=z,conf=.1,device=0)[0];o[z]=(r.boxes.xyxy.cpu().numpy(),r.keypoints.data.cpu().numpy())
        for t in bx:      # one zoomed crop per fighter
            x1,y1,x2,y2=bx[t];cx,cy,s=(x1+x2)/2,(y1+y2)/2,max(x2-x1,y2-y1)*1.25;A=np.array([[640/s,0,320-cx*640/s],[0,640/s,320-cy*640/s]])
            r=m.predict(cv2.warpAffine(img[...,::-1],A,(640,640),flags=cv2.INTER_AREA),verbose=False,imgsz=640,conf=.1,device=0)[0];kk=r.keypoints.data.cpu().numpy().copy();kk[...,:2]=(kk[...,:2]-A[:,2])*s/640;o["crop",t]=(r.boxes.xyxy.cpu().numpy(),kk)
        Y[f]=o
'''+s[b:]
open("sam_syn.py","w").write(s)
