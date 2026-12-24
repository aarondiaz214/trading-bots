from engine import *
C,idx,P=load(); T=pd.to_datetime((idx+1)*1800,unit='s')
V=[C.index(x) for x in 'BTC ETH SOL XRP BNB DOGE ADA LINK AVAX LTC DOT BCH NEAR XLM AAVE'.split()]
R0=np.load('R0.npy',mmap_mode='r'); F=rules(P['c'],P['h'],P['l']); start=int(np.searchsorted((idx+1)*1800,1609459200))+1
def rep(tag,d,cost=.003):
    n=d.r-cost; day=d.t.dt.date; g=n.groupby(day).sum(); k=max(1,int(np.ceil(.01*len(n)))); 
    print(f"{tag}: n={len(n)} net avg {n.mean()*1e4:.0f}bps win {100*(n>0).mean():.1f}% PF {n[n>0].sum()/-n[n<0].sum():.2f} | w/o best 1% {n.sort_values()[:-k].mean()*1e4:.0f} | w/o best 10 days {n[~day.isin(g.nlargest(10).index)].mean()*1e4:.0f} | worst {n.min()*100:.1f}% best {n.max()*100:.1f}%")
def equity(d,cost=.003):
    # account split evenly over coins of one episode; one episode at a time (24h from first signal)
    d=d.sort_values('i'); e=[];s=-10**9;q=-1
    for i in d.i:
        if i-s>=48: s=i;q+=1
        e.append(q)
    d=d.assign(e=e); fst=d.groupby('e').first(); 
    x=d[d.i==d.groupby('e').i.transform('first')].groupby('e').agg(r=('r','mean'),t=('t','first'),k=('r','size')); n=x.r-cost; eq=(1+n).cumprod(); dd=(eq/eq.cummax()-1).min()
    print(f"   one basket at a time: {len(n)} baskets, avg {n.mean()*1e4:.0f}bps (t={n.mean()/n.std()*np.sqrt(len(n)):.2f}), win {100*(n>0).mean():.0f}%, total {100*(eq.iloc[-1]-1):.0f}%, max drawdown {100*dd:.0f}%"); print('   by year %',(100*(1+n).groupby(x.t.dt.year).prod()-100).round(0).to_dict())
    ls=(n<=0).astype(int); print('   longest losing streak',int(ls.groupby((ls==0).cumsum()).sum().max()))
def get(nm,cols,h,sg):
    Y=cool(F[nm]); Y[:start]=False; i,j=np.nonzero(Y); m=np.isin(j,cols); i,j=i[m],j[m]; return pd.DataFrame(dict(i=i,j=j,t=T[i],r=sg*np.array(R0[h][i,j]))).dropna()
for tag,cols in(('BUY 24h, 20 main',list(range(20))),('BUY 24h, 15 unopened',list(range(20,35))),('BUY 24h, 15 with Coinbase perp',V)):
    d=get('B1',cols,5,1); rep(tag,d); rep('   at 0.50% cost',d,.005); equity(d)
    if cols==V: print('   last 12 months'); rep('   ',d[d.t>='2025-12-20']); print('   per coin net bps',{C[j]:round((g.r.mean()-.003)*1e4) for j,g in d.groupby('j')})
d=get('S1',list(range(20)),5,-1); rep('SELL 24h, 20 main',d); equity(d)
btc=P['c'][:,0]; s=btc[start]; print('BTC buy&hold %',round(100*(pd.Series(btc).ffill().iloc[-1]/s-1)), 'EW coins mean 24h drift bps',round(1e4*np.nanmean(R0[5][start:,:20]),1))
d=get('B1',list(range(20)),5,1); print('basket exposure hours frac', 'x')
