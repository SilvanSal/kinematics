s=open("fit.py").read()
a="        if N>30: T0=savgol_filter(median_filter(T0,(9,1)),15,2,axis=0)\n"
assert a in s
s=s.replace(a,"""        cut=[0]+[i for i in range(1,N) if frames[i]-frames[i-1]>3]+[N]
        for u,v in zip(cut,cut[1:]):
            n=v-u;wl=min(15,n-(1-n%2))
            if wl>=5: T0[u:v]=savgol_filter(median_filter(T0[u:v],(min(9,wl),1),mode='nearest'),wl,2,axis=0)
""")
open("fit.py","w").write(s)
