# RED TEAM: which kind of "overbought" is worth selling in a bear market? Known years only. 2018-20 stays sealed for sells.
from v3 import *
C,idx,P=load(); o,h,l,c=(P[k] for k in 'ohlc'); F=rules(c,h,l); lc=np.log(c); r=np.vstack([np.full((1,35),np.nan),np.diff(lc,axis=0)]); m=loo_med(r); sg=F['sig']; z=r/sig if False else r/sg
D=lambda X:pd.DataFrame(X); lag=lambda X,q:np.vstack([np.full((q,35),np.nan),X[:-q]]); roll=lambda X:D(X).rolling(N,min_periods=mp).mean().to_numpy()
ok=np.isfinite(r)&np.isfinite(m); a_=np.where(ok,r,np.nan); b_=np.where(ok,m,np.nan); beta=lag((roll(a_*b_)-roll(a_)*roll(b_))/(roll(b_*b_)-roll(b_)**2),1); share=beta*m/r
_,m200=daily200(); ma=m200.reindex(idx//48).to_numpy(); btc=D(c[:,0]).ffill()[0].to_numpy(); bear=btc<ma; yr=pd.to_datetime((idx+1)*1800,unit='s').year.to_numpy(); live=(idx+1)*1800>=TS('2021-01-01')
def st(k): return (lc-lag(lc,k))/(sg*np.sqrt(k))
s24=st(48); s72=st(144); low8=lag(D(l).rolling(8,min_periods=8).min().to_numpy(),1); d1=D(r); up=d1.clip(lower=0).ewm(alpha=1/14,min_periods=14).mean(); dn=(-d1.clip(upper=0)).ewm(alpha=1/14,min_periods=14).mean(); rsi=(100-100/(1+up/dn)).to_numpy()
hot=D(s24).rolling(8,min_periods=1).max().to_numpy(); el=F['el']
up4=(z>=4)&(share>=.5); y4=cool(np.nan_to_num(up4).astype(bool)); w4=(D(y4.sum(1)).rolling(48,min_periods=1).sum().shift(1)[0].to_numpy()>0)[:,None]
sm=st(48)-0; mk24=np.nanmedian(s24,1)[:,None]
R={'spike up, market-led (mirror of BUY)':up4,'  first spike':up4&~w4,'  second spike':up4&w4,'spike up, this coin only':(z>=4)&(share<.5),
'stretched 24h rise >=2':(s24>=2),'stretched 24h rise >=3':(s24>=3),'whole market stretched >=1.5':(s24>=1.5)&(mk24>=1.5),'RSI above 80':(rsi>=80),
'stretched >=2 then loses 4h low':(hot>=2)&(c<low8),'market stretched then loses 4h low':(hot>=1.5)&(D(np.repeat(mk24,35,1)).rolling(8,min_periods=1).max().to_numpy()>=1.5)&(c<low8),
'stretched 72h rise >=2':(s72>=2),'72h rise >=2 then loses 4h low':(D(s72).rolling(8,min_periods=1).max().to_numpy()>=2)&(c<low8),'lost 4h low, no stretch (plain)':(hot<1)&(c<low8)}
main=np.arange(35)<20
def ret(H): 
    q=np.full(c.shape,np.nan); q[:-H-1]=o[1+H:]/o[1:-H]-1; return -q
RT={H:ret(H) for H in(8,16,48)}
def evm(X,H,sel):
    Y=cool(np.nan_to_num(X).astype(bool)&el&live[:,None]&bear[:,None],48)&sel; i,j=np.nonzero(Y); x=RT[H][i,j]; k=np.isfinite(x); i=i[k];x=x[k]
    if len(x)<10: return None
    e=[];s=-10**9;q=-1
    for a in i:
        if a-s>48: s=a;q+=1
        e.append(q)
    g=pd.Series(x).groupby(e).mean(); return len(x),len(g),100*x.mean(),100*g.mean(),100*(g>0).mean(),g.mean()/g.std()*len(g)**.5,100*x.min()
if __name__=='__main__':
    S={'main 21-23':main&(yr<=2023)[:,None],'main 24-26':main&(yr>=2024)[:,None],'other 15':np.broadcast_to(~main,c.shape)}
    print('bear share of time %.0f%%'%(100*bear[live].mean()),'random 24h SELL in bear: main %.2f%%'%(100*np.nanmean(RT[48][live&bear][:,:20])))
    for H in(8,16,48):
        print(f'\nSELL in bear, hold {H//2}h | signals, events, avg/signal, avg/event, events right, t, worst')
        for n,X in R.items():
            print(f'{n:38s}',' | '.join('%4d %3d %5.2f %5.2f %3.0f%% t%4.1f %4.0f'%v if (v:=evm(X,H,s)) else '-' for s in S.values()))
