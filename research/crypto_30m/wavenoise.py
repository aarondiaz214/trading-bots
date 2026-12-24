import sys; from engine import *
C,idx,P=load(); c,h,l=P['c'],P['h'],P['l']; r=np.vstack([np.full((1,35),np.nan),np.diff(np.log(c),axis=0)]); up=np.log(h/c);dn=np.log(l/c); start=int(np.searchsorted((idx+1)*1800,1609459200))+1
for s in range(int(sys.argv[1]),30,2):
    rng=np.random.default_rng(9000+s); o=np.arange(len(r))
    for b in range(0,len(r),1440): o[b:b+1440]=rng.choice(o[b:b+1440],len(o[b:b+1440]))
    rs=r[o]
    for b in range(0,len(r),1440): rs[b:b+1440]-=np.nanmean(r[b:b+1440],0)
    cs=np.where(np.isfinite(rs),np.exp(np.nancumsum(rs,0)),np.nan); F=rules(cs,cs*np.exp(up[o]),cs*np.exp(dn[o])); Y=cool(F['B1']); Y[:start]=False
    hit=(rs/F['sig']<=-4); oth=hit.sum(1)[:,None]-hit; pv=pd.DataFrame(oth).rolling(48,min_periods=1).sum().shift(1).to_numpy(); Rt=np.vstack([cs[48:]/cs[:-48]-1,np.full((48,35),np.nan)]); i,j=np.nonzero(Y); w=pv[i,j]>0; y=Rt[i,j]; m=j<20
    print(round(100*(np.nanmean(y[w&m])-np.nanmean(y[~w&m])),2),round(w[m].mean(),2),flush=True)
