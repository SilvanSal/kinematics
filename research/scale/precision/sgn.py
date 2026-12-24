from an_syn import *
for n in ("best","samweight2"):
    for t,fr,X in pickle.load(open(f"syn_{n}.pkl","rb")):
        T_=np.array([TR[t][f] for f in fr]);d=np.array([(X[i]-T_[i])@cam(f)[0].T for i,f in enumerate(fr)])*100
        pz=d[:,[9,10],2].mean(1);ls=lambda Z:Z[:,15:21,1].min(1)*100
        print(n,t,"pelvis depth err med %.1f sd %.1f | per segment"%(np.median(pz),pz.std()),[round(float(np.median(pz[[a<=f<b for f in fr]])),1) for a,b in((122,136),(160,174),(230,272),(278,299))],"| lowest sole truth %.1f fit %.1f"%(np.median(ls(T_)),np.median(ls(X))),"ankle 2D up err",np.median(d[:,[13,14],1]).round(1))
