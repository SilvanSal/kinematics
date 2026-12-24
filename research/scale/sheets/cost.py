import math
t=lambda w,h:math.ceil(math.ceil(w/32)*math.ceil(h/32)*1.2)
F=2160;act=.30*F
def usd(i,o,pi,po,b=.5):return f"in {i/1e6:.3f}M out {o/1e6:.3f}M  std ${i/1e6*pi+o/1e6*po:.2f}  batch ${b*(i/1e6*pi+o/1e6*po):.2f}"
print("ref 768x432",t(768,432),"x4",4*t(768,432),"| whole 30fps",F*30*404/1e6,"M $",round(F*30*404/1e6*8,1))
n=math.ceil(F*8/36);i=n*(t(960,960)+60);o=n*400;print("S1 sheets",n,t(960,960))
for nm,pi,po in(("Luna",.1,.5),("Terra",1,5),("Sol",2,10),("Astra",8,40)):print("  S1 whole fight 8fps 160px",nm,usd(i,o,pi,po))
ds=n*560;print("  S1 DeepSeek (960x960 ~529 tok est)",usd(ds,o,.15,.6,1))
n=math.ceil(act*1.25)
for c in(192,256):
    i=n*(t(4*c,4*c)+100);o=n*300
    for nm,pi,po in(("Sol",2,10),("Astra",8,40)):print(f"S2 {n} sheets 4x4x{c} tok {t(4*c,4*c)}",nm,usd(i,o,pi,po))
for m in(500,1000):print("S3 contact sheets",m,t(768,576),usd(m*(t(768,576)+100),m*300,8,40))
q=.05*(F-act);print("S4 audit",round(q),"s",usd(q*(1229+100),q*300,8,40))
for name,fr in(("active 15fps",act*15),("whole 30fps",F*30),("200 rescue frames",200)):
    for r in(0,1500):print("joints",name,int(fr),"reasoning",r,usd(fr*(t(384,384)+30),fr*(220+r),8,40))
