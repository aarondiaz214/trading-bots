import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from wave import *
print('second-wave BUY, max hold 24h'); 
sets={'main 2021-23':main&(yr<=2023),'main 2024-26':main&(yr>=2024),'unopened':~main,'15 perps':V,'15 perps last 12m':V&(T[i]>='2025-12-20')}
Hm={}
for k in('climax','refill'):
    eb=np.array([exit_bar(k,a,b,48) for a,b in zip(i,j)]); Hm[k]=eb<i+48
    aft=np.array([o[min(a+49,len(idx)-1),b]/o[t+1,b]-1 for a,b,t in zip(i,j,eb)]); m=main&W1&Hm[k]; print(k,'mark appears in %.0f%% of main trades; price from mark to the 24h point: avg %.2f%%, fell %.0f%%'%(100*Hm[k][main&W1].mean(),100*np.nanmean(aft[m]),100*np.nanmean(aft[m]<0)))
for t,m in sets.items():
    m=m&W1; print(t,m.sum())
    for n,y in(('hold 24h',X['time24']),('sell all at climax mark',X['climax_24h']),('sell half at climax mark',(X['time24']+X['climax_24h'])/2),('sell all at refill mark',X['refill_24h'])):
        x=y[m];x=x[np.isfinite(x)]-.003; print(f"   {n:25s} net {100*x.mean():5.2f}% win {100*(x>0).mean():.0f}% PF {x[x>0].sum()/-x[x<0].sum():.2f} worst {100*x.min():.0f}% spread {100*x.std():.1f}%")
R=pd.DataFrame(dict(t=T[i],coin=np.array(C)[j],w=W1,ret=X['time24'],clim=X['climax_24h'])); R.to_csv('wave_trades.csv',index=False)
for cn in('SOL','BTC','ETH'):
    d=R[(R.coin==cn)&R.w&(R.t>='2026-02-01')]; print(cn,len(d),'$',round(((d.ret-.003).sum()*1000),1),[str(a)[5:16] for a in d.t])
d=E=None
from exits import *
# matched-moment comparison for second wave
hour4=((idx+1)*1800//14400)%6; Z=np.zeros_like(Y); Z[i[W1&main],j[W1&main]]=True; Rt=np.load('R0.npy',mmap_mode='r')[5:6]; ev,ct=match(Z,F,hour4,'ord',np.random.default_rng(1),start); e,k=diffs(ev,ct,Rt,1); b=boot(e-k,block[ev[:,0]]); print('second wave vs matched moments, 24h: +%.2f%% [%.2f,%.2f] p %.4f'%(100*b['mu'][0],100*b['lo'][0],100*b['hi'][0],b['p']))
