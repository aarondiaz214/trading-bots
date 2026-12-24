# BUY only. Written before looking: choose on 2021-2023 main coins, then judge on 2024-2026 and on the 15 unopened coins.
from engine import *
C,idx,P=load(); T=pd.to_datetime((idx+1)*1800,unit='s'); o,h,l,c=(P[k] for k in 'ohlc'); F=rules(c,h,l); start=int(np.searchsorted((idx+1)*1800,1609459200))+1
Y=cool(F['B1']); Y[:start]=False; i,j=np.nonzero(Y); yr=T[i].year.to_numpy(); main=j<20
raw={x:pd.read_pickle(f'c30/{x}.pkl').set_index('b30').reindex(idx) for x in C}; q=np.column_stack([raw[x].q for x in C]); tb=np.column_stack([raw[x].tb for x in C])
r=np.vstack([np.full((1,35),np.nan),np.diff(np.log(c),axis=0)]); z=r/F['sig']; low8=pd.DataFrame(l).rolling(8,min_periods=8).min().shift(1).to_numpy()
CAP={'time12':24,'time24':48,'time48':96,'time72':144}
def exit_bar(kind,a,k,cap):
    """a = signal candle; entry at open a+1. Returns the candle whose close triggers the exit, or a+cap"""
    e=o[a+1,k]; U=e*F['sig'][a,k]*np.sqrt(8); peak=0
    for t in range(a+1,a+cap):
        x=c[t,k]
        if not np.isfinite(x): continue
        peak=max(peak,h[t,k]-e)
        if kind=='refill' and x>=c[a-1,k]: return t                  # whole drop bought back
        if kind=='climax' and z[t,k]>=3 and x>e: return t            # one outsized up candle while in profit
        if kind=='stall' and peak>=U and x<low8[t,k]: return t       # rallied a typical 4h move, then lost the last 4h low
    return a+cap
def ret(eb):
    ok=eb+1<len(idx); R=np.full(len(i),np.nan); R[ok]=o[eb[ok]+1,j[ok]]/o[i[ok]+1,j[ok]]-1; return R
if __name__=='__main__':
    res={}; hold={}; hit={}
    for n,cp in CAP.items(): eb=i+cp; res[n]=ret(eb); hold[n]=np.full(len(i),cp/2.)
    for k in('refill','climax','stall'):
        for cp in(48,144):
            eb=np.array([exit_bar(k,a,b,cp) if a+cp+1<len(idx) else a+cp for a,b in zip(i,j)]); n=f'{k}_{cp//2}h'; res[n]=ret(eb); hold[n]=(eb-i)/2; hit[n]=eb<i+cp
    np.savez('exits.npz',i=i,j=j,yr=yr,**res)
    sets={'choose: main 2021-23':main&(yr<=2023),'judge: main 2024-26':main&(yr>=2024),'judge: unopened':~main,'last 12m main':main&(T[i]>='2025-12-20')}
    for s,m in sets.items():
        print('\n',s,m.sum()); 
        for n,R in res.items():
            x=R[m]; x=x[np.isfinite(x)]-.003; hh=hit.get(n); print(f"  {n:12s} net {100*x.mean():6.2f}%  median {100*np.median(x):5.2f}%  win {100*(x>0).mean():.0f}%  PF {x[x>0].sum()/-x[x<0].sum():.2f}  worst {100*x.min():.0f}%  avg hold {hold[n][m].mean():.0f}h"+(f"  marked {100*hh[m].mean():.0f}%" if hh is not None else ''))
