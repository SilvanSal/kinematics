"""second truth: bodies turned and re-posed away from anything SAM or the fit said"""
from fit import *
h=Head();rng=np.random.default_rng(7);out=[]
for d in pickle.load(open("fit_fullS1.pkl","rb")):
    fr=np.array(d["fr"]);n=len(fr);R=(rv(T32(d["dr"]))@T32(d["R0"])).numpy();dp=d["dp"].copy();T=d["T"].copy()
    for a,b in((62,155),(155,200),(200,274),(274,480)):
        m=(fr>=a)&(fr<b);y=np.radians(rng.choice([-1,1])*rng.uniform(15,30));Ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]]);R[m]=Ry@R[m]
        off=rng.normal(0,.15,130);off[44:62]=rng.normal(0,.08,18);dp[m,:130]+=off
    b_=Body(h,T32(d["shp"]))
    with torch.no_grad(): X=b_.kp(T32(R),T32(d["pose0"]+dp),T32(d["hand"]),T32(d["sc0"]+d["ds"]).expand(n,-1))[0][:,:70].numpy()*d["k"]
    pel=d["X"][:,[9,10]].mean(1);T=pel-X[:,[9,10]].mean(1);T[:,1]=-X[:,15:21,1].min(1)+.004
    # keep height steps smooth
    from scipy.signal import savgol_filter;T[:,1]=savgol_filter(T[:,1],9,2)
    e=dict(d);e.update(dr=np.zeros_like(d["dr"]),R0=R.astype(np.float32),dp=dp.astype(np.float32),T=T.astype(np.float32),X=(X+T[:,None]).astype(np.float32));out.append(e)
    print(d["t"],"changed vs old, body-relative cm",np.linalg.norm((X-X[:,[9,10]].mean(1,keepdims=True))-(d["X"]-d["X"][:,[9,10]].mean(1,keepdims=True)),axis=-1)[:,:21].mean()*100)
pickle.dump(out,open("truth2.pkl","wb"))
