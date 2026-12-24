import sys,os,pickle; OUT=os.path.dirname(os.path.abspath(__file__)); P=os.path.abspath(OUT+"/../../precision"); os.chdir(P); sys.path[:0]=[P]; sys.argv=["x"]; from fit_syn import *
P_,X0,X=run("tuned"); r={}
for p,x in zip(P_,X): r[p.t]=dict(fr=p.fr,dr=p.dr.detach().numpy(),dp=p.dp.detach().numpy(),ds=p.ds.detach().numpy(),T=p.T.detach().numpy(),R0=p.R0.numpy(),pose0=p.pose0.numpy(),sc0=p.sc0.numpy(),k=float(p.k),T0=p.T0.numpy(),X=x,shp=p.shp.numpy())
pickle.dump(r,open(OUT+"/adam_syn.pkl","wb"))
