import sys,glob,numpy as np,pandas as pd,json,os
c=sys.argv[1]; R='/home/claude/r30/'; os.makedirs(R+'c30',exist_ok=True); os.makedirs(R+'c1',exist_ok=True)
F=sorted(glob.glob(f'{R}data/{c}/1m/**/*.csv',recursive=True))
D=pd.concat([pd.read_csv(f,usecols=['timestamp','open','high','low','close','quote_volume','taker_buy_quote_volume']) for f in F],ignore_index=True)
raw=len(D); t=D.timestamp.to_numpy('int64')
if t.max()>10**14: t=np.where(t>10**14,t//1000,t)          # microsecond stamps, if any
D['t']=t; order_bad=int((np.diff(t)<=0).sum()); offgrid=int((t%60000!=0).sum())
D=D.sort_values('t',kind='stable'); dup=int(D.t.duplicated().sum()); conflict=0
if dup:
    g=D[D.t.duplicated(keep=False)]; conflict=int((g.groupby('t').close.nunique()>1).sum()); D=D.drop_duplicates('t')
o,h,l,k=(D[x].to_numpy() for x in('open','high','low','close'))
bad=int(((h<np.maximum(o,k))|(l>np.minimum(o,k))|(l<=0)|~np.isfinite(o+h+l+k)).sum())
t=D.t.to_numpy(); missing=int((t[-1]-t[0])//60000+1-len(t)); nov=int((D.quote_volume==0).sum())
np.savez(f'{R}c1/{c}.npz',t=t,o=o,h=h,l=l,c=k,q=D.quote_volume.to_numpy('f4'),b=D.taker_buy_quote_volume.to_numpy('f4'))
D['b30']=t//1800000
G=D.groupby('b30').agg(n=('t','size'),o=('open','first'),h=('high','max'),l=('low','min'),c=('close','last'),q=('quote_volume','sum'),tb=('taker_buy_quote_volume','sum'))
full=G[G.n==30]; full.drop(columns='n').reset_index().to_pickle(f'{R}c30/{c}.pkl')
print(json.dumps(dict(coin=c,files=len(F),rows=raw,first=str(pd.Timestamp(t[0],unit='ms')),last=str(pd.Timestamp(t[-1],unit='ms')),order_bad=order_bad,offgrid=offgrid,dup=dup,conflict=conflict,bad_ohlc=bad,missing_min=missing,zero_vol_min=nov,bars30=len(full),partial30_dropped=int((G.n<30).sum()))))
