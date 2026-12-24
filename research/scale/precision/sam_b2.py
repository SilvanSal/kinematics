from samrun import *
r=raw();tr={}
from floor import kpd
bx={t:kpd(t)[1] for t in(10,9)};items=[];v=cv2.VideoCapture(D+"video.mp4");f=-1
while True:
    ok,im=v.read();f+=1
    if not ok:break
    if f<62 or f%2 or f not in TH: continue
    ids=[t for t in(10,9) if f in bx[t]]
    if ids: items.append((f,cv2.cvtColor(im,cv2.COLOR_BGR2RGB),{t:bx[t][f] for t in ids},{},cam(f)[1]))
print(len(items));runsam(items,{"B":(1,None)},"sam_b2.pkl")
