from samrun import *
M=pickle.load(open("masks.pkl","rb"));items=[]
for f,o in M.items():
    ids=[t for t in(10,9) if ("box",t) in o and ("full",t) in o]
    if not ids: continue
    img=cv2.cvtColor(cv2.imdecode(o["img"],1),cv2.COLOR_BGR2RGB)
    items.append((f,img,{t:o["box",t] for t in ids},{("mesh",t):o["mesh"]==t for t in ids},cam(f)[1]))
print(len(items),"frames")
runsam(items,{"A":(0,None),"B":(1,None),"C":(0,"mesh"),"D":(1,"mesh")},"sam_real.pkl")
