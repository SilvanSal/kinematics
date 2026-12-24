import cv2,numpy as np
R="C:/Users/Admin/Documents/Programming/Movement_Analysis/"
for c in ["yt_0vnOfawuQF4_5-13","yt_isLkzN3d7rA"]:
    v=cv2.VideoCapture(R+"out/"+c+"/video.mp4");p=None;d=[]
    while 1:
        ok,f=v.read()
        if not ok:break
        g=cv2.resize(cv2.cvtColor(f,6),(480,270)).astype(np.float32)
        if p is not None:d.append(np.abs(g-p).mean())
        p=g
    d=np.array(d);np.save(c+"_diff.npy",d);print(c,len(d),np.percentile(d,[1,5,25,50,75,95]).round(2),"share<0.3:",(d<.3).mean().round(3),"share<.6",(d<.6).mean().round(3));print(d[250:300].round(1))
