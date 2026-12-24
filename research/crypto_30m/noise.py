import sys; from engine import *
C,idx,P=load(); c,h,l=P['c'],P['h'],P['l']; lc=np.log(c); r=np.vstack([np.full((1,35),np.nan),np.diff(lc,axis=0)])
up=np.log(h/c);dn=np.log(l/c); hour4=((idx+1)*1800//14400)%6; start=int(np.searchsorted((idx+1)*1800,1609459200))+1; block=(idx*1800)//(28*86400)
first=int(sys.argv[1]); 
if False:   # vectorised rules must equal the frozen counter
    F=rules(c,h,l); T=pd.to_datetime((idx+1)*1800,unit='s'); E=pd.read_csv('signal_counts_events.csv')
    for nm in('B1','S1'):
        Y=cool(F[nm]); Y[:start]=False; i,j=np.nonzero(Y); a=set(zip(T[i].astype(str),np.array(C)[j])); q=E[E.rule==nm]; b=set(zip(q.time.astype(str),q.coin)); print(nm,'engine',len(a),'frozen',len(b),'same',len(a&b),flush=True)
for s in range(first,60,2):
    rng=np.random.default_rng(1000+s); o=np.arange(len(r))       # shuffle whole rows inside 30-day blocks: kills predictability, keeps coin links
    for b in range(0,len(r),1440): o[b:b+1440]=rng.choice(o[b:b+1440],len(o[b:b+1440]))
    rs=r[o]
    for b in range(0,len(r),1440): rs[b:b+1440]-=np.nanmean(rs[b:b+1440],0)*0+np.nanmean(r[b:b+1440],0)
    filled=np.nancumsum(rs,0); cs=np.where(np.isfinite(rs),np.exp(filled),np.nan); F=rules(cs,cs*np.exp(up[o]),cs*np.exp(dn[o]))
    Rt=np.array([np.vstack([cs[q:]/cs[:-q]-1,np.full((q,35),np.nan)]) for q in HOLD]); out=[]
    for nm,sg in(('B1',1),('S1',-1)):
        Y=cool(F[nm]); Y[:start]=False; Y[:,20:]=False; ev,ct=match(Y,F,hour4,'ord',rng,start); e,k=diffs(ev,ct,Rt,sg); b=boot(e-k,block[ev[:,0]],2000,s); out+=[b['n'],round(b['p'],4),round(b['mu'][3]*1e4,1)]
    print(s,*out,flush=True)
