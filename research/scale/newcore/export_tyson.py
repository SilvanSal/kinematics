import sys; P=r"C:\Users\Admin\AppData\Local\Temp\claude\722ff2835c63afbc\cf5ffe96-e50c-413f-be87-a6e7abdddc0e\scratchpad\precision"; HERE=sys.path[0]; sys.path[0]=P
from core import *
g=np.arange(62,480); cs=[cam(int(f)) for f in g]; tr=tracks(); ra=raw()
pickle.dump(dict(grid=g,R=np.array([c[0] for c in cs]),f=np.array([c[1] for c in cs]),C=np.asarray(cs[0][2],float),kp={t:{int(a):k for u in ids for a,k in zip(tr[u]["frames"],tr[u]["kp"])} for t,ids in ((10,(10,)),(9,(9,48)))},raw={t:{k:np.asarray(v) for k,v in ra[t].items()} for t in (10,9)}),open(HERE+"/tyson_in.pkl","wb"))
