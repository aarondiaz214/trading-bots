# SELL v1 FROZEN: BTC < 200d avg; RSI(14) >= 70 at a 30m close; 72h return <= -1 (in units of sigma*sqrt(144)); one per coin per 24h; short next open; 10% stop; 24h exit.
# PASS (first-candle score): >=30 events; mean after 0.30% >= +0.50%; median net > 0; >=55% profitable; mean without best > 0.
import os; from v3 import *
def sells(P,idx,t0,t1,H=48,stop=.10):
    o,h,l,c=(P[k] for k in 'ohlc'); F=rules(c,h,l); sg=F['sig']; lc=np.log(c); D=lambda X:pd.DataFrame(X); d=D(np.vstack([np.full((1,35),np.nan),np.diff(lc,axis=0)]))
    up=d.clip(lower=0).ewm(alpha=1/14,min_periods=14).mean(); dn=(-d.clip(upper=0)).ewm(alpha=1/14,min_periods=14).mean(); rsi=(100-100/(1+up/dn)).to_numpy()
    s72=(lc-np.vstack([np.full((144,35),np.nan),lc[:-144]]))/(sg*12); _,m2=daily200(); ma=m2.reindex(idx//48).to_numpy(); b=D(c[:,0]).ffill()[0].to_numpy(); cl=(idx+1)*1800
    Y=cool((rsi>=70)&(s72<=-1)&F['el']&(b<ma)[:,None]&((cl>=t0)&(cl<t1))[:,None],48); out=[]
    for a,k in zip(*np.nonzero(Y)):
        if a+1+H>=len(idx): continue
        e=o[a+1,k]; x=o[a+1+H,k]; lv=e*(1+stop); hit=np.flatnonzero(h[a+1:a+1+H,k]>=lv)
        if not np.isfinite(e): continue
        if len(hit): r=1-max(lv,o[a+1+hit[0],k])/e
        elif np.isfinite(x): r=1-x/e
        else: continue
        out.append((a,pd.Timestamp(int(cl[a]),unit='s'),NAMES[k],r,len(hit)>0))
    return pd.DataFrame(out,columns=['a','t','coin','ret','stopped'])
def first(i,x,gap=48):
    q=[];s=-10**9
    for a,g in pd.DataFrame(dict(i=i,x=x)).groupby('i'):
        if a-s>gap: s=a; q.append((a,g.x.mean()))
    return pd.DataFrame(q,columns=['a','r'])
def show(t,d):
    f=first(d.a.to_numpy(),d.ret.to_numpy()).r; print(f'{t}: signals {len(d)} avg {100*d.ret.mean():.2f}% right {100*(d.ret>0).mean():.0f}% worst {100*d.ret.min():.0f}% | first-candle events {len(f)} avg {100*f.mean():.2f}% right {100*(f>0).mean():.0f}%'); return f
def sealed():
    raw={c_:pd.read_pickle(f'old/{c_}.pkl').set_index('b30')[['o','h','l','c']] for c_ in NAMES if os.path.exists(f'old/{c_}.pkl')}
    idx=np.arange(TS('2017-08-17')//1800,TS('2021-01-03')//1800)
    for c_ in raw: n=pd.read_pickle(f'c30/{c_}.pkl').set_index('b30')[['o','h','l','c']]; raw[c_]=pd.concat([raw[c_],n[n.index>raw[c_].index.max()]])
    return idx,{k:np.column_stack([raw[x][k].reindex(idx) if x in raw else np.full(len(idx),np.nan) for x in NAMES]) for k in 'ohlc'}
