import numpy as np,scipy.io.wavfile as w,scipy.signal as S,json,cv2
from trig import R,load
r,a=w.read("tyson.wav");a=a/32768.;f,t,Z=S.stft(a,r,nperseg=512,noverlap=512-80)   # 5ms hop
for lo,hi in((60,400),(400,2000),(2000,7000)):
    e=np.log(np.abs(Z[(f>=lo)&(f<hi)]).sum(0)+1e-6);fl=np.maximum(e-np.concatenate([np.full(6,e[0]),e[:-6]]),0)
    z=(fl-np.median(fl))/(np.std(fl)+1e-9);pk,_=S.find_peaks(z,height=2,distance=20);tp=t[pk]
    L=[4.4,4.733,4.933,6.217,6.7]
    hit=[bool(np.any(np.abs(tp-x)<=.1)) for x in L];ch=np.mean([np.any(np.abs(tp-x)<=.1) for x in np.arange(.2,7.8,.01)])
    print(f"band {lo}-{hi}: {len(tp)} onsets in 8 s, label moments within 100 ms {sum(hit)}/5 {hit}, chance {ch:.0%}",tp.round(2))
# true resolution: share of detail lost when frame goes down to N lines and back
for c,fr in(("yt_0vnOfawuQF4_5-13",[60,200,300,420]),("yt_isLkzN3d7rA",[200,700,1500])):
    v=cv2.VideoCapture(R+f"out/{c}/video.mp4")
    for N in(270,360,480,540,720):
        p=[]
        for i in fr:
            v.set(1,i);g=cv2.cvtColor(v.read()[1],6)
            b=cv2.resize(cv2.resize(g,(N*16//9,N),interpolation=cv2.INTER_AREA),(1920,1080),interpolation=cv2.INTER_CUBIC);p.append(cv2.PSNR(g,b))
        print(c[:6],f"{N} lines -> PSNR {np.mean(p):.1f} dB")
    X=load(c,480 if "0vn" in c else 2448)
    for x,n in zip(X,("ath","opp")):
        hw=np.nanmedian(np.linalg.norm(x[:,3]-x[:,4],axis=1));tor=np.nanmedian(np.linalg.norm((x[:,5]+x[:,6])/2-(x[:,11]+x[:,12])/2,axis=1));print(n,"torso px",round(tor),"head height ~",round(tor*.45))
# worst/mean time from a random contact to nearest sampled frame
for fps in(4,8,10,15,30):print(fps,"fps: nearest frame to contact: worst",round(500/fps),"ms, P(<=25ms)=",f"{min(1,50/(1000/fps)):.0%}","P(<=33ms)=",f"{min(1,66/(1000/fps)):.0%}")
