import cv2,sys,numpy as np
c=cv2.VideoCapture(sys.argv[1]); o=[]
for f in range(410):
    ok,im=c.read()
    if f in(398,399,400,402,403,405):
        q=cv2.resize(im[130:430,1080:1380],None,fx=2.2,fy=2.2,interpolation=cv2.INTER_CUBIC)
        for x in range(1100,1380,50): cv2.line(q,(int((x-1080)*2.2),0),(int((x-1080)*2.2),660),(0,255,255) if x%100==0 else (0,120,120),1); cv2.putText(q,str(x),(int((x-1080)*2.2)+2,12),0,.4,(0,255,255),1)
        for y in range(150,430,50): cv2.line(q,(0,int((y-130)*2.2)),(660,int((y-130)*2.2)),(0,255,255) if y%100==0 else (0,120,120),1); cv2.putText(q,str(y),(2,int((y-130)*2.2)-2),0,.4,(0,255,255),1)
        cv2.putText(q,f"f{f}",(580,640),0,.8,(0,0,255),2); o.append(q)
cv2.imwrite("hard2.jpg",np.vstack([np.hstack(o[i:i+3]) for i in(0,3)]))
