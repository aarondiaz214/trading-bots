# v3 FROZEN: v2 second-wave BUY + BTC above its 200-day average (200 completed daily closes) + 20% stop + 24h exit.
# PASS MARKS fixed before opening Jul 2018 - Dec 2020 (from ChatGPT's review): >=30 events; event mean >= +0.50% after 0.30% costs; median event > 0; >=55% events up; mean > 0 without best event.
from engine import *
NAMES='BTC ETH SOL XRP BNB DOGE ADA LINK AVAX LTC DOT TRX ATOM UNI BCH ETC FIL NEAR XLM AAVE APT ARB OP SUI SHIB PEPE ALGO VET SAND EOS XTZ TON ICP INJ RUNE'.split()
def daily200():
    import os; a=pd.read_pickle('old/BTC.pkl').set_index('b30').c; b=pd.read_pickle('c30/BTC.pkl').set_index('b30').c; s=pd.concat([a,b]); s=s[~s.index.duplicated()].sort_index(); d=s.groupby(s.index//48).last(); return s,d.rolling(200).mean().shift(1)      # yesterday's value
def run(P,idx,t0,t1,delay=0,stop=.20,H=48):
    o,h,l,c=(P[k] for k in 'ohlc'); F=rules(c,h,l); Y=cool(F['B1']); cl=(idx+1)*1800; allb=pd.DataFrame(Y.sum(1)).rolling(48,min_periods=1).sum().shift(1)[0].to_numpy()
    _,m200=daily200(); ma=m200.reindex(idx//48).to_numpy(); btc=pd.Series(c[:,0]).ffill().to_numpy(); out=[]
    for a,b in zip(*np.nonzero(Y)):
        if not(t0<=cl[a]<t1) or a+1+delay+H>=len(idx): continue
        q=a+1+delay; e=o[q,b]; x=o[q+H,b]
        if not np.isfinite(e): continue
        L=l[q:q+H,b]; lv=e*(1-stop); hit=np.flatnonzero(L<=lv)
        if len(hit): f=q+hit[0]; r=min(lv,o[f,b])/e-1
        elif np.isfinite(x): r=x/e-1
        else: continue
        out.append((a,b,pd.Timestamp(int(cl[a]),unit='s'),NAMES[b],allb[a]>0,btc[a]>ma[a],r,(x/e-1),bool(len(hit)),int(np.isfinite(c[a]).sum())))
    return pd.DataFrame(out,columns='a b t coin wave bull ret hold stopped coins'.split())
def ev(d):
    d=d.sort_values('a'); e=[];s=-10**9;k=-1
    for a in d.a:
        if a-s>48: s=a;k+=1
        e.append(k)
    return d.assign(e=e).groupby('e').agg(r=('ret','mean'),t=('t','first'),n=('ret','size'))
def rep(t,d,cost=.003):
    if not len(d): print(t,'none'); return
    g=ev(d); x=g.r; print(f"{t:34s} signals {len(d):4d} avg {100*d.ret.mean():5.2f}% up {100*(d.ret>0).mean():.0f}% worst {100*d.ret.min():.0f}% stops {100*d.stopped.mean():.0f}% | EVENTS {len(g):3d} avg {100*x.mean():5.2f}% (after costs {100*(x.mean()-cost):5.2f}%) median {100*x.median():5.2f}% up {100*(x>0).mean():.0f}% w/o best {100*x.drop(x.idxmax()).mean():5.2f}% t={x.mean()/x.std()*len(x)**.5 if len(x)>1 else 0:.1f}")
TS=lambda s:int(pd.Timestamp(s).timestamp())
if __name__=='__main__':
    C,idx,P=load(); print('KNOWN YEARS 2021-26, 35 coins, raw chart moves')
    for dl in(0,1):
        d=run(P,idx,TS('2021-01-01'),TS('2027-01-01'),dl); q=d[d.wave&d.bull]; rep(f'v3, entry {30*dl} min late',q)
        if dl==0:
            for y,g in q.groupby(q.t.dt.year): rep(f'   {y}',g)
            for cn in('BTC','ETH','SOL','XRP'): rep('   '+cn,q[q.coin==cn])
            q.to_csv('v3_known.csv',index=False)
