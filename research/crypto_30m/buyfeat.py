from exits import *; import json,glob
D='/tmp/claude-tool-results/356c5b97-b3a9-53e4-a622-4274376840e5/'
print('--- Coinbase vs our prices'); bt=pd.read_csv('buy_trades.csv',parse_dates=['entry'])
for f,cn,t in(('toolu_018rVPZiJsxAMnoU69feh1mg-dd2c0f0b.txt','SOL','2022-01-10 14:30'),('toolu_01TtudmeGLJKxGigzoQJF2Wg-3b5557f1.txt','BTC','2023-05-01 02:00'),('toolu_01PDAoqa5fxi5e8X6Sat6mvM-f741865b.txt','ETH','2024-07-04 02:00'),('toolu_01HhxWLt7GRcEV6Eq1SEofDG-e7908120.txt','BTC','2026-01-31 14:30')):
    k={int(x['start']):float(x['open']) for x in json.load(open(D+f))['candles']}; a=int(pd.Timestamp(t).timestamp()); g=k.get(a+86400,np.nan)/k.get(a,np.nan)-1; m=bt[(bt.coin==cn)&(bt.entry==t)].ret.iloc[0]; print(cn,t,'Coinbase %.2f%%  ours %.2f%%'%(100*g,100*m))
B=F['B1']|F['CS']; lc=np.log(c); sg=F['sig']; U=sg*np.sqrt(8)
br=(z<=-4).sum(1); fired=pd.DataFrame(Y.sum(1)).rolling(48,min_periods=1).sum().shift(1)[0].to_numpy()
d1=pd.DataFrame(r); up_=d1.clip(lower=0).ewm(alpha=1/14,min_periods=14).mean(); dn_=(-d1.clip(upper=0)).ewm(alpha=1/14,min_periods=14).mean(); rsi=(100-100/(1+up_/dn_)).to_numpy()
lag=lambda X,n:np.vstack([np.full((n,35),np.nan),X[:-n]])
vr=q/lag(pd.DataFrame(q).rolling(48,min_periods=40).mean().to_numpy(),1); s48=lag(d1.rolling(48,min_periods=40).std().to_numpy(),1)/sg
mret=loo_med(r); b30=pd.Series(c[:,0]).ffill(); b30=(b30/b30.shift(1440)-1).to_numpy()
wick=(c-l)/(h-l)
ft=dict(shock_size=-z[i,j],coins_hit_together=br[i],coins_hit_earlier_24h=fired[i],trend_24h_before=(lag(lc,1)-lag(lc,49))[i,j]/U[i,j],coin_30d_trend=(lag(lc,1)-lag(lc,1440))[i,j],btc_30d_trend=b30[i],rsi_before=lag(rsi,1)[i,j],volume_burst=vr[i,j],volatility_state=s48[i,j],sell_pressure=(1-tb/q)[i,j],close_off_low=wick[i,j])
E_=np.load('exits.npz'); block=(idx*1800)//(28*86400); tr=main&(yr<=2023); J1=main&(yr>=2024); J2=~main
def gap(y,hi,m,B=4000,seed=3):
    m=m&np.isfinite(y); b=block[i][m]; u,bi=np.unique(b,return_inverse=True); K=len(u); H=hi[m]; yy=y[m]
    s1=np.bincount(bi,yy*H,K);n1=np.bincount(bi,H*1.,K);s0=np.bincount(bi,yy*(~H),K);n0=np.bincount(bi,(~H)*1.,K); w=np.random.default_rng(seed).multinomial(K,np.ones(K)/K,B).astype(float)
    g=(w@s1)/(w@n1)-(w@s0)/(w@n0); d=s1.sum()/n1.sum()-s0.sum()/n0.sum(); return d*100,np.percentile(g,2.5)*100,np.percentile(g,97.5)*100,yy[H].mean()*100-.3,yy[~H].mean()*100-.3
for hold in('time24','time72'):
    y=E_[hold]; print('\n###',hold,'  feature: good side chosen on 2021-23 | gain of good side vs other side, %/trade [95% range]')
    for n,v in ft.items():
        cut=np.nanmedian(v[tr]); hi=v>cut; g=gap(y,hi,tr)
        if g[0]<0: hi=~hi&np.isfinite(v)
        side=('above' if g[0]>=0 else 'below')+f' {cut:.2f}'
        a,b_,e=(gap(y,hi,m) for m in(tr,J1,J2)); print(f'{n:22s}{side:14s} train {a[0]:5.2f} | 2024-26 {b_[0]:5.2f} [{b_[1]:.2f},{b_[2]:.2f}] good {b_[3]:.2f} other {b_[4]:.2f} | unopened {e[0]:5.2f} [{e[1]:.2f},{e[2]:.2f}]  n {int((hi&J1).sum())}')
