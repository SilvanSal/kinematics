from layout import *
C=Clip("yt_0vnOfawuQF4_5-13",480,60)
for f in(264,284,296,373,402):
    ms=[-200,-133,-67,-33,0,33,100,200];fr=[f+round(m*60/1000) for m in ms]
    b=C.box(np.arange(f-12,f+13))
    for s in(192,256,384):
        im=sheet([C.crop(i,b,s) for i in fr],4,[f"{m:+d}ms" for m in ms])
        cv2.imwrite(f"strip_{f}_{s}.jpg",im,[1,90]);print(f,s,im.shape[1::-1],"patches",patches(*im.shape[1::-1]),"tok",tok(*im.shape[1::-1]),"window px",round(b[2]))
