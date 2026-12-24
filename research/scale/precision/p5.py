s=open("fit.py").read()
s=s.replace('DEF=dict(','DEF=dict(hip=1.,d2w=1.,')
s=s.replace('L=dict(d2=(gm(e2,16.)*p.obs[...,2]*CW).sum())','hw=CW.clone();hw[[11,12]]*=w["hip"];L=dict(d2=w["d2w"]*(gm(e2,16.)*p.obs[...,2]*hw).sum())')
open("fit.py","w").write(s)
s=open("fit_syn.py").read()
s=s.replace(" samweight2=",''' nohip=dict(c="B",w=dict(sam2d=2.,awr=250,hip=0)),
 lowyolo=dict(c="B",w=dict(sam2d=2.,awr=250,hip=0,d2w=.2)),
 noyolo=dict(c="B",w=dict(sam2d=2.,awr=250,d2w=0)),
 det2=dict(c="B",orc=.02,w=dict(sam2d=0,awr=250,s2d=.02)),
 det3=dict(c="B",orc=.03,w=dict(sam2d=0.,awr=250,s2d=.03)),
 tuned=dict(c="B",w=dict(sam2d=2.,awr=250,hip=0,d2w=.2,p3=.05)),
 samweight2=''')
open("fit_syn.py","w").write(s)
