import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from sell2 import *
def first(i,x,gap=48):
    """only signals on the FIRST candle of each event: known at the time, so rally length cannot leak in"""
    d=pd.DataFrame(dict(i=i,x=x)).sort_values('i'); out=[];s=-10**9
    for a,g in d.groupby('i'):
        if a-s>gap: s=a; out.append(g.x.mean())
    return np.array(out)
def T_(x): return f'{len(x):4d} {100*x.mean():5.2f}% right {100*(x>0).mean():.0f}% t{x.mean()/x.std()*len(x)**.5:4.1f}' if len(x)>5 else '-'
if __name__=='__main__':
    print('CHALLENGE THE BUY: unbiased first-candle score')
    for t,f in(('known 2021-26','v3_known.csv'),('sealed 2018-20','sealed_trades.csv')):
        d=pd.read_csv(f); d=d[d.wave&d.bull]; print(' ',t,'per signal',T_(d.ret.to_numpy()),'| first candle of each event',T_(first(d.a,d.ret)))
        dd=pd.to_datetime(d.t).dt.date; g=d.groupby(dd).ret.mean(); print('     per calendar day',T_(g.to_numpy()))
    Hs=(48,144,336); RT.update({H:ret(H) for H in Hs}); s7=st(336); mk7=np.nanmedian(s7,1)[:,None]; g7=lc-lag(lc,336); m50=D(btc).rolling(2400,min_periods=1200).mean()[0].to_numpy(); b50=((btc>m50))[:,None]
    dn4=(z<=-4)&(share>=.5); yd=cool(np.nan_to_num(dn4).astype(bool)); wd=(D(yd.sum(1)).rolling(48,min_periods=1).sum().shift(1)[0].to_numpy()>0)[:,None]
    red8=c<low8; s7hot=D(s7).rolling(48,min_periods=1).max().to_numpy()
    R3={'RSI80':ob,'7-day rise stretched >=1.5':s7>=1.5,'7-day rise stretched >=2':s7>=2,'7d >=1.5 then 24h turns down':(s7hot>=1.5)&(s24<0),'coin up 20%+ in 7 days':g7>=np.log(1.2),'coin up 30%+ in 7 days':g7>=np.log(1.3),
    'market 7d stretched >=1':(s7>=1)&(mk7>=1),'BTC back over 50-day in bear, RSI80':ob&b50,'BTC under 50-day, RSI80':ob&~b50,'FIRST market-led flush (not overbought)':dn4&~wd,'24h down & 72h down, RSI bounce>=60':(rsi>=60)&(s72<=-1)}
    S={'main 21-23':main&(yr<=2023)[:,None],'main 24-26':main&(yr>=2024)[:,None],'other 15':np.broadcast_to(~main,c.shape)}
    for H in Hs:
        print(f'\nSELL in bear, hold {H//48} day(s): per signal n avg | first candle of event')
        for k,X in R3.items():
            Y=cool(np.nan_to_num(X).astype(bool)&el&live[:,None]&bear[:,None],H); s_=[]
            for m_ in S.values():
                i,j=np.nonzero(Y&m_); x=RT[H][i,j]; q=np.isfinite(x); s_.append(f'{q.sum():4d} {100*x[q].mean():5.2f}% ; {T_(first(i[q],x[q],H))}' if q.sum()>9 else '-')
            print(f'{k:40s}',' | '.join(s_))
