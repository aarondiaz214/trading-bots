import os; from v3 import *
raw={}
for c_ in NAMES:
    p=f'old/{c_}.pkl'; q=f'c30/{c_}.pkl'
    if os.path.exists(p): raw[c_]=pd.read_pickle(p).set_index('b30')[['o','h','l','c']]
idx=np.arange(TS('2017-08-17')//1800,TS('2021-01-03')//1800)
for c_ in raw:      # candles after Dec 2020 only so that late-December holds can finish
    n=pd.read_pickle(f'c30/{c_}.pkl').set_index('b30')[['o','h','l','c']]; s=pd.concat([raw[c_],n[n.index>raw[c_].index.max()]]); raw[c_]=s[~s.index.duplicated()]
P={k:np.column_stack([raw[x][k].reindex(idx) if x in raw else np.full(len(idx),np.nan) for x in NAMES]) for k in 'ohlc'}
d=run(P,idx,TS('2018-07-01'),TS('2021-01-01')); d.to_csv('sealed_trades.csv',index=False)
print('other coins available: min %d median %d max %d'%(d.coins.min(),d.coins.median(),d.coins.max()),'first signal',d.t.min())
v=d[d.wave&d.bull]; rep('PRIMARY v3',v); g=ev(v); x=g.r
marks=[('at least 30 events',len(g)>=30),('event mean after costs >= 0.50%',x.mean()-.003>=.005),('median above 0',x.median()>0),('55% of events up',(x>0).mean()>=.55),('positive without best event',x.drop(x.idxmax()).mean()>0)]
for a,b in marks: print('   ','PASS' if b else 'FAIL',a)
for y,k in v.groupby(v.t.dt.year): rep(f'   {y}',k)
print('SECONDARY'); rep('second wave, BTC below 200d (skipped)',d[d.wave&~d.bull]); rep('first drop, BTC above 200d (skipped)',d[~d.wave&d.bull]); rep('first drop, BTC below 200d (skipped)',d[~d.wave&~d.bull])
w=v.assign(ret=v.hold,stopped=False); rep('v3 without the stop',w)
print(v.groupby('coin').ret.agg(['size','mean']).assign(mean=lambda z:(100*z['mean']).round(2)).T.to_string())
