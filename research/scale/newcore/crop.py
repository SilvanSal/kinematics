import cv2,sys,glob,numpy as np
c=cv2.VideoCapture(sys.argv[1]); print(c.get(7),c.get(5)); o=[]
for f in range(410):
    ok,im=c.read()
    if f in(394,396,398,399,400,402,403,405,408):
        q=im[130:560,960:1460].copy()
        for x in range(0,500,100): cv2.line(q,(x,0),(x,8),(0,255,255),1); cv2.putText(q,str(960+x),(x+2,18),0,.4,(0,255,255),1)
        for y in range(70,430,100): cv2.line(q,(0,y),(8,y),(0,255,255),1); cv2.putText(q,str(130+y),(10,y+4),0,.4,(0,255,255),1)
        cv2.putText(q,f"f{f}",(400,20),0,.6,(0,0,255),2); o.append(q)
cv2.imwrite("hard.jpg",np.vstack([np.hstack(o[i:i+3]) for i in(0,3,6)]))
