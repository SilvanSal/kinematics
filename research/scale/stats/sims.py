import numpy as np
from scipy import stats
rng=np.random.default_rng(1)
print("=== A. fights x rounds: smallest real difference between two fighters found with 80% power (5% level), percentage points")
# connect rate: mean 26 %, SD over fights 7.5 pp (Retos 2023, 640 records) ~ fighter 5 + fight/opponent 5 (split = GUESS), round 3 (GUESS), 51 punches/round
def se(K,R,n=51,p=.263,sf=5,sr=3): return np.sqrt(sf**2/K+sr**2/(K*R)+1e4*p*(1-p)/(n*K*R))
for K in (1,3,5,10,20): print(f" {K:2} fights:"," ".join(f"{R:2} rounds each {2.8*np.sqrt(2)*se(K,R):4.1f} |" for R in (2,4,8)))
print(" same 40 rounds: 5 fights x 8 =",round(2.8*2**.5*se(5,8),1)," 10 x 4 =",round(2.8*2**.5*se(10,4),1)," 20 x 2 =",round(2.8*2**.5*se(20,2),1))
for sf in (2,8): print(f" sensitivity fight SD {sf}: 10x4 {2.8*2**.5*se(10,4,sf=sf):.1f}, 10x8 {2.8*2**.5*se(10,8,sf=sf):.1f}, 5x8 {2.8*2**.5*se(5,8,sf=sf):.1f}")
for K in (1,3,10): print(f" reliability of a fighter's profile number (fighter SD 5): {K} fights x 8 rounds {25/(25+se(K,8)**2):.2f}")

print("\n=== D1. False alarms when punches are counted as independent (two fighters, SAME true rate, 10 fights x 400 punches)")
fp=[0,0]; T=4000
for _ in range(T):
    f=np.clip(.263+.05*rng.standard_normal((2,10)),.02,.9); x=rng.binomial(400,f); p=x.sum(1)/4000; pb=p.mean()
    fp[0]+=abs(p[0]-p[1])/np.sqrt(2*pb*(1-pb)/4000)>1.96; fp[1]+=stats.ttest_ind(x[0],x[1]).pvalue<.05
print(f" pooled punches: {fp[0]/T:.0%} false alarms; fights as the unit: {fp[1]/T:.0%} (should be 5%)")

print("\n=== B. Measurement error: share of lead hooks. 100 rounds per fighter, 10-s windows, audit = random windows labelled by the user")
types=6; true_mix=np.array([.44,.20,.15,.09,.06,.06])
def conf(acc):
    C=np.full((6,6),(1-acc)/5); np.fill_diagonal(C,acc)
    # confusions mostly same family/hand: lead hook<->jab/lead upper
    M=np.array([[0,2,3,1,2,1],[2,0,1,3,1,2],[3,1,0,2,4,1],[1,3,2,0,1,4],[2,1,4,1,0,2],[1,2,1,4,2,0]],float); M/=M.sum(1,keepdims=True)
    return acc*np.eye(6)+(1-acc)*M
def make(mix,rec,acc,fa,W=1800,rate=2.83):
    lam=rate*rng.gamma(1.5,1/1.5,W)
    t=rng.poisson(lam[:,None]*mix); m=np.zeros((W,6),int); C=conf(acc)
    det=rng.binomial(t,rec)
    for k in range(6): m+=np.array([rng.multinomial(n,C[k]) for n in det[:,k]])
    m+=rng.poisson(fa*lam[:,None]*np.array([.3,.15,.2,.15,.1,.1])); return t,m
good=(np.array([.93,.9,.85,.85,.75,.75]),.88,.08); bad=(np.array([.8,.75,.6,.6,.45,.45]),.70,.2)
def share(x): return x[:,2].sum()/max(x.sum(),1)
def est(t,m,a):
    N=len(t); idx=rng.choice(N,a,replace=False); ta,ma=t[idx].astype(float),m[idx].astype(float)
    yh=ta[:,2]; yt=ta.sum(1); xh=ma[:,2]; xt=ma.sum(1)
    def reg(y,x,full):   # tuned difference estimator (PPI++ / regression estimator in surveys)
        b=np.cov(y,x)[0,1]/max(x.var(ddof=1),1e-9); return y.mean()+b*(full-x.mean())
    return yh.sum()/max(yt.sum(),1), reg(yh,xh,m[:,2].mean())/reg(yt,xt,m.sum(1).mean())
for name,q in (("good reader (modern film)",good),("weak reader (old film)",bad)):
    nv=[]; res={a:[] for a in (18,36,72,144)}
    for _ in range(150):
        t,m=make(true_mix,*q); s=share(t); nv.append(share(m)-s)
        for a in res: res[a].append(np.array(est(t,m,a))-s)
    print(f" {name}: true 15.0 %, raw machine count off by {np.mean(nv)*100:+.1f} pp (never shrinks with more fights)")
    for a in res:
        e=np.array(res[a])*100; print(f"   audit {a*10/60:4.0f} min of video: error (rms) labels only {np.sqrt((e[:,0]**2).mean()):.1f} pp, machine + audit {np.sqrt((e[:,1]**2).mean()):.1f} pp")
# total count bias
t,m=make(true_mix,*good); t2,m2=make(true_mix,*bad); print(f" thrown counts, same truth: machine/true good {m.sum()/t.sum():.2f}, weak {m2.sum()/t2.sum():.2f} -> old-era fighter looks {1-(m2.sum()/t2.sum())/(m.sum()/t.sum()):.0%} less active")

print("\n=== C. Capture-recapture: 500 real punches, detectors find ~70% and ~80%; 'hard to see' shared by both")
from scipy.special import expit
from scipy.optimize import brentq
for s in (0,1,2,3):
    v=rng.standard_normal(200000); a1=brentq(lambda a:expit(a+s*v).mean()-.7,-9,9); a2=brentq(lambda a:expit(a+s*v).mean()-.8,-9,9); r=[];r2=[];u=[]
    for _ in range(1500):
        v=rng.standard_normal(500); A=rng.random(500)<expit(a1+s*v); B=rng.random(500)<expit(a2+s*v)
        r.append((A.sum()+1)*(B.sum()+1)/((A&B).sum()+1)-1); u.append((A|B).sum())
        # false alarms 10% of each list, unmatched
        fa=.1; na=A.sum()*(1+fa); nb=B.sum()*(1+fa); r2.append((na+1)*(nb+1)/((A&B).sum()+1)-1)
    print(f" shared difficulty {s}: union {np.mean(u):.0f}, estimate {np.mean(r):.0f} (sd {np.std(r):.0f}), with 10% false alarms uncorrected {np.mean(r2):.0f}")

print("\n=== D2. Sequences: how many 3-punch combinations survive the errors")
for name,rec,acc,fa in (("today (3/6 found, 2/3 type)",.5,.67,.2),("fair",.8,.8,.1),("good",.92,.9,.05),("very good",.97,.95,.02)):
    tot=ok=obs=obsok=0
    for _ in range(6000):
        L=1+rng.geometric(.45); s=[(i,rng.integers(6)) for i in range(L)]; o=[]
        for i,k in s:
            if rng.random()<rec: o.append((i,k if rng.random()<acc else (k+rng.integers(1,6))%6))
            if rng.random()<fa: o.append((None,rng.integers(6)))
        T3=[tuple(s[i:i+3]) for i in range(L-2)]; O3=[tuple(o[i:i+3]) for i in range(len(o)-2)]
        tot+=len(T3); obs+=len(O3); h=len(set(T3)&set(O3)); ok+=h
    print(f" {name}: {ok/tot:.0%} of true triples read exactly; {ok/max(obs,1):.0%} of the triples in the data are true")

print("\n=== D3. Conditional pattern: 'answers the jab with a counter' 30 % vs a field at 20 %; events needed, 80% power")
def need(p1,p2,alpha): z=stats.norm.isf(alpha/2)+.8416; return z*z*(p1*(1-p1))/(p1-p2)**2
for d in (.40,.30,.25): print(f" {d:.0%} vs 20 %: one planned question {need(d,.2,.05):.0f} events, 200 patterns searched {need(d,.2,.05/200):.0f}, x2 for clustering in fights {2*need(d,.2,.05/200):.0f}")
print(" mining 200 patterns x 10 fighters with no real difference: naive p<.05 gives ~100 'discoveries'; simulated BH:",end=" ")
c=[]; 
for _ in range(300):
    p=np.sort(rng.random(2000)); k=np.where(p<=.1*np.arange(1,2001)/2000)[0]; c.append(len(k))
print(f"{np.mean(c):.1f} on average")

print("\n=== D4. Shrinkage: 10 fighters, 5 fights each, true fighter SD 5 pp, fight SD 5 pp")
e0=[];e1=[];top0=[];top1=[]
for _ in range(4000):
    mu=26+5*rng.standard_normal(10); K=rng.integers(2,9,10); s2=(25+3)/K; x=mu+np.sqrt(s2)*rng.standard_normal(10)
    tau=max(np.var(x,ddof=1)-s2.mean(),1); w=tau/(tau+s2); g=np.average(x,weights=1/(tau+s2)); y=g+w*(x-g)
    e0.append((x-mu)**2); e1.append((y-mu)**2)
print(f" rms error raw {np.sqrt(np.mean(e0)):.2f} pp, partially pooled {np.sqrt(np.mean(e1)):.2f} pp")

print("\n=== E. Tells: hand drops d cm before the hook vs before the cross; natural spread 5 cm")
for noise in (3,6,10):
    for d in (3,5):
        sd=np.hypot(5,noise); f=lambda al:2*((stats.norm.isf(al/2)+.8416)*sd/d)**2
        print(f" one-event measuring error {noise:2} cm, tell {d} cm: {f(.05):4.0f} per punch type (1 question), {f(.05/30):4.0f} (30 features x types searched); single punch predicted right {stats.norm.cdf(d/(2*sd)):.0%} (coin 50%)")

print("\n=== F. Share of the round covered by 'exchange' clips (47 bursts per 3 min, 2.2 punches each)")
for pad in (.3,.5,1,1.5):
    sh=[]
    for _ in range(300):
        st=np.sort(rng.random(47)*180); du=.3+.35*rng.poisson(1.2,47); g=np.zeros(1800,bool)
        for a,b in zip(st,du): g[int(max(0,(a-pad)*10)):int((a+b+pad)*10)]=True
        sh.append(g.mean())
    print(f" {pad} s before and after: {np.mean(sh):.0%}")
