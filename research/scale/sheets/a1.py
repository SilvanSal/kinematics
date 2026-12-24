import cv2,numpy as np,json
R="C:/Users/Admin/Documents/Programming/Movement_Analysis/out/"
c="yt_0vnOfawuQF4_5-13"
v=cv2.VideoCapture(R+c+"/video.mp4")
fr=[264,284,296,373,402]
A,B=[np.load(R+c+f"/skeleton_{r}.npz",allow_pickle=True) for r in("athlete","opponent")]
rows=[]
for f in fr:
    v.set(1,f);ok,im=v.read()
    for z,col in((A,(0,0,255)),(B,(0,255,0))):
        i=np.where(z["frames"]==f)[0]
        if len(i):
            for k,(x,y,cf) in enumerate(z["kp2d"][i[0]]):
                if cf>.3: cv2.circle(im,(int(x),int(y)),9 if k in(9,10) else 5,col,-1)
    cv2.putText(im,str(f),(40,80),0,3,(255,255,255),5)
    rows.append(cv2.resize(im,(960,540)))
rows.append(np.zeros_like(rows[0]))
cv2.imwrite("labels_overview.jpg",np.vstack([np.hstack(rows[i:i+2]) for i in(0,2,4)]))
