from sell_v1 import *
import glob
f=sorted(glob.glob('fresh/pkl/*.pkl')); FN=[x.split('/')[-1][:-4] for x in f]; t0=TS('2018-04-01')//1800; idx=np.arange(t0,TS('2026-12-20')//1800)
def ref(c_):
    n=pd.read_pickle(f'c30/{c_}.pkl').set_index('b30')[['o','h','l','c']]; p=f'old/{c_}.pkl'
    if os.path.exists(p): a=pd.read_pickle(p).set_index('b30')[['o','h','l','c']]; n=pd.concat([a,n[n.index>a.index.max()]])
    return n
A={x:ref(x) for x in NAMES}; B={n:pd.read_pickle(p).set_index('b30')[['o','h','l','c']] for n,p in zip(FN,f)}
mk=lambda S:{k:np.column_stack([v[k].reindex(idx) for v in S.values()]) for k in 'ohlc'}
P,Q=mk(A),mk(B); cl=(idx+1)*1800; _,m2=daily200(); ma=m2.reindex(idx//48).to_numpy(); btc=pd.Series(P['c'][:,0]).ffill().to_numpy(); bear=(btc<ma)&np.isfinite(ma); bull=btc>ma; live=cl>=TS('2018-07-01')
o,h,l,c=(Q[k] for k in 'ohlc'); lc=np.log(c); D=lambda X:pd.DataFrame(X); r=np.vstack([np.full((1,c.shape[1]),np.nan),np.diff(lc,axis=0)]); W=c.shape[1]; lag=lambda X,q:np.vstack([np.full((q,W),np.nan),X[:-q]])
sg=lag(D(r).rolling(N,min_periods=mp).std().to_numpy(),1); d=D(r); up=d.clip(lower=0).ewm(alpha=1/14,min_periods=14).mean(); dn=(-d.clip(upper=0)).ewm(alpha=1/14,min_periods=14).mean(); rsi=(100-100/(1+up/dn)).to_numpy(); s72=(lc-lag(lc,144))/(sg*12)
def trades(Y,sgn,stop):
    out=[]
    for a,k in zip(*np.nonzero(Y)):
        if a+49>=len(idx): continue
        e=o[a+1,k]; x=o[a+49,k]
        if not np.isfinite(e): continue
        adv=(l[a+1:a+49,k]<=e*(1-stop)) if sgn>0 else (h[a+1:a+49,k]>=e*(1+stop)); H=np.flatnonzero(adv)
        if len(H): q=o[a+1+H[0],k]; p=min(e*(1-stop),q) if sgn>0 else max(e*(1+stop),q)
        elif np.isfinite(x): p=x
        else: continue
        out.append((a,pd.Timestamp(int(cl[a]),unit='s'),FN[k],sgn*(p/e-1),len(H)>0))
    return pd.DataFrame(out,columns=['a','t','coin','ret','stopped'])
def marks(t,d):
    g=show(t,d); x=g-.003
    for a,b in(('events',len(x)>=30),(f'net mean {100*x.mean():.2f}%',x.mean()>=.005),(f'net median {100*x.median():.2f}%',x.median()>0),(f'profitable {100*(x>0).mean():.0f}%',(x>0).mean()>=.55),(f'without best {100*x.drop(x.idxmax()).mean():.2f}%',x.drop(x.idxmax()).mean()>0)): print('    ','PASS' if b else 'FAIL',a)
    y=d.groupby(d.t.dt.year).ret.agg(['size','mean']); print('     by year',{int(k):(int(v['size']),round(100*v['mean'],2)) for k,v in y.iterrows()})
print('fresh coins',W); ds=trades(cool((rsi>=70)&(s72<=-1)&(bear&live)[:,None],48),-1,.10); marks('SELL locked rule, fresh coins',ds); ds.to_csv('fresh_sells.csv',index=False)
F=rules(P['c'],P['h'],P['l']); yb=cool(F['B1']); w=pd.DataFrame(yb.sum(1)).rolling(48,min_periods=1).sum().shift(1)[0].to_numpy()>0
rm_=np.vstack([np.full((1,35),np.nan),np.diff(np.log(P['c']),axis=0)]); m=np.nanmedian(rm_,1); m[np.isfinite(rm_).sum(1)<9]=np.nan; M=np.repeat(m[:,None],W,1); ok=np.isfinite(r)&np.isfinite(M); a_=np.where(ok,r,np.nan); b_=np.where(ok,M,np.nan); R_=lambda X:D(X).rolling(N,min_periods=mp).mean().to_numpy()
be=lag((R_(a_*b_)-R_(a_)*R_(b_))/(R_(b_*b_)-R_(b_)**2),1); yf=cool((r/sg<=-4)&(be*M/r>=.5)&live[:,None],48)
db=trades(yf&(w&bull)[:,None],1,.20); marks('BUY locked rule, fresh coins',db); db.to_csv('fresh_buys.csv',index=False)
