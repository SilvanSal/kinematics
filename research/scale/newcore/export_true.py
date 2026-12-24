import sys,os,pickle,numpy as np; HOM=os.path.dirname(os.path.abspath(__file__)); P=os.path.abspath(HOM+"/../../precision"); os.chdir(P); sys.path[:0]=[P]; sys.argv=["x"]
from fit import *
o={}
for nm,f in ((1,"fit_fullS1.pkl"),(2,"truth2.pkl")):
    for d in pickle.load(open(f,"rb")): o[nm,d["t"]]=dict(fr=np.array(d["fr"]),R=(rv(T32(d["dr"]))@T32(d["R0"])).numpy(),pose=np.asarray(d["pose0"])+np.asarray(d["dp"]),hand=np.asarray(d["hand"]),sc=np.asarray(d["sc0"]+d["ds"]),shp=np.asarray(d["shp"]),T=np.asarray(d["T"]))
pickle.dump(o,open(HOM+"/true_par.pkl","wb")); print({k:v["pose"].shape for k,v in o.items()})
