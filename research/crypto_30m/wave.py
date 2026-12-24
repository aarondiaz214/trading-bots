from exits import *; import sys
hit=(z<=-4); oth=hit.sum(1)[:,None]-hit      # other coins with a sharp drop in each candle (needs only price and sigma: easy to run live)
prev=pd.DataFrame(oth).rolling(48,min_periods=1).sum().shift(1).to_numpy()
allb=pd.DataFrame(Y.sum(1)).rolling(48,min_periods=1).sum().shift(1)[0].to_numpy()
W1=allb[i]>0; W2=prev[i,j]>0; X=np.load('exits.npz'); block=(idx*1800)//(28*86400); V=np.isin(j,[C.index(x) for x in 'BTC ETH SOL XRP BNB DOGE ADA LINK AVAX LTC DOT BCH NEAR XLM AAVE'.split()])
print('agreement of simple and exact definitions %.1f%%'%(100*(W1==W2).mean()))
def ep(ii):
    n=0;s=-10**9
    for a in np.sort(ii):
        if a-s>48: s=a;n+=1
    return n
def line(t,m,y,cost=.003):
    x=y[m]; ok=np.isfinite(x); x=x[ok]-cost; d=pd.Series(x,index=T[i[m][ok]].date); g=d.groupby(level=0).sum(); print(f"  {t:26s} n {len(x):5d} episodes {ep(i[m]):4d} net {100*x.mean():6.2f}% med {100*np.median(x):5.2f}% win {100*(x>0).mean():.0f}% PF {x[x>0].sum()/-x[x<0].sum():.2f} no-best-10-days {100*d[~d.index.isin(g.nlargest(10).index)].mean():5.2f}% worst {100*x.min():.0f}%")
for nm,W in(('EXACT',W1),('SIMPLE',W2)):
    for h_ in('time24','time72'):
        y=X[h_]; print('\n',nm,h_)
        for t,m in(('main 2021-23',main&(yr<=2023)),('main 2024-26',main&(yr>=2024)),('unopened',~main),('perps all',V),('perps last 12m',V&(T[i]>='2025-12-20'))): line(t+' FIRST',m&~W,y); line(t+' SECOND',m&W,y)
        print('  by year main second/first',{int(a):(round(100*(np.nanmean(y[main&W&(yr==a)])-.003),2),round(100*(np.nanmean(y[main&~W&(yr==a)])-.003),2)) for a in range(2021,2027)})
def slots(m,H,K,cost=.003):
    pnl=np.zeros(len(idx)); busy=np.full(35,-1)
    for a,b in sorted(zip(i[m],j[m])):
        if a+H+1>=len(idx) or a<busy[b]: continue
        busy[b]=a+H; p=pd.Series(c[a:a+H+1,b]).ffill().to_numpy(); pnl[a+1:a+H+1]+=np.diff(p)/p[0]/K; pnl[a+1]-=cost/K
    s=pd.Series(pnl,index=T); s=s[s.index>='2021']; eq=1+s.cumsum(); return 'total %.0f%% worst drop %.0f%% by year %s'%(100*(eq.iloc[-1]-1),100*(eq-eq.cummax()).min(),(100*s.groupby(s.index.year).sum()).round(0).to_dict())
for t,W in(('all BUY',np.ones(len(i),bool)),('second wave exact',W1),('second wave simple',W2)):
    for H in(48,144): print('ACCOUNT 15 perps equal stake',t,H//2,'h',slots(V&W,H,15))
