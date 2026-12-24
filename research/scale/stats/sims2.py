import numpy as np
rng=np.random.default_rng(2)
# G. where should the user's labels go? 5000 candidate punches of one fighter, two readers (video model, small local model)
W=np.array([.12,.68,.20]); p=np.array([.95,.01,.35])   # share of candidates; true lead-hook probability: both say hook / both say other / they disagree
print("true share",round((W*p).sum()*100,1))
for n in (50,100,200,400):
    sd=np.sqrt(p*(1-p)); ney=W*sd/(W*sd).sum(); nn=np.maximum(np.round(ney*n),5)
    random=np.sqrt((W*p).sum()*(1-(W*p).sum())/n); prop=np.sqrt((W*sd**2).sum()/n); opt=np.sqrt((W**2*sd**2/nn).sum())
    print(f" {n} labelled punches: error at random {random*100:.1f} pp, random + corrected by machine {prop*100:.1f} pp, mostly on disagreements {opt*100:.1f} pp (allocation {nn.astype(int)})")
# H. what 20-36 px skeleton offset does to range classes and to the ring zone. 3D-distance errors: independent per event vs shared per camera shot
for name,ind,shared in (("error differs per event",.15,0),("error shared within a camera shot",0,.15)):
    e=[]
    for _ in range(2000):
        shots=rng.integers(0,60,500); d=.9+.25*rng.standard_normal(500)+.0
        m=d+ind*rng.standard_normal(500)+shared*rng.standard_normal(60)[shots]; e.append((m.mean()-d.mean())*100)
    print(f" mean punching distance over 500 punches, 15 cm {name}: error {np.std(e):.1f} cm")
# I. counter window at 25 fps: latency from contact to reply, true mean 350 vs 400 ms, sd 120 ms; timing error +-1 frame (40 ms) on both ends
from scipy import stats
for d in (.05,.03,.02):
    sd=np.hypot(.12,.04/np.sqrt(12)*np.sqrt(2)); sd3=np.hypot(sd,.05); f=lambda s:2*((1.96+.8416)*s/d)**2
    print(f" reply-time difference {d*1000:.0f} ms at 25 fps: {f(sd):.0f} replies per fighter; with sloppy event times (+-50 ms sd) {f(sd3):.0f}")
