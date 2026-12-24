import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from sell import *
ob=(rsi>=80); n_ob=(np.nan_to_num(rsi)>=70).sum(1)[:,None]/np.maximum(np.isfinite(rsi).sum(1),1)[:,None]      # share of coins hot right now
b8=st(8); bz=s24[:,[0]]; mr8=D(m).rolling(48,min_periods=40).sum().to_numpy(); rel=s24-mk24
was=D(np.where(np.isfinite(rsi),rsi,0)).rolling(8,min_periods=1).max().to_numpy()>=80; red=c<o; cross=(rsi<70)&(lag(rsi,1)>=70)&was
s200=m200.diff(20).reindex(idx//48).to_numpy(); fall=(s200<0)[:,None]; deep=((btc/ma-1)<-.15)[:,None]
R2={'RSI80':ob,'RSI80, few coins hot (<25%)':ob&(n_ob<.25),'RSI80, many coins hot (>=25%)':ob&(n_ob>=.25),'RSI80, few hot (<10%)':ob&(n_ob<.10),
'RSI80 & market flat (24h median <1)':ob&(mk24<1),'RSI80, first red candle after':was&red&~lag(red.astype(float),1).astype(bool),'RSI80 then crosses under 70':cross,'cross under 70, few hot':cross&(n_ob<.25),
'RSI85':rsi>=85,'RSI75, few hot':(rsi>=75)&(n_ob<.25),'RSI70, few hot':(rsi>=70)&(n_ob<.25),'RSI80 & 200d falling':ob&fall,'RSI80 & BTC 15% under 200d':ob&deep,'RSI80 few hot, 200d falling':ob&(n_ob<.25)&fall}
if __name__=='__main__':
    S={'main 21-23':main&(yr<=2023)[:,None],'main 24-26':main&(yr>=2024)[:,None],'other 15':np.broadcast_to(~main,c.shape)}
    for H in(16,48):
        print(f'\nSELL in bear, hold {H//2}h | signals, events, avg/signal, avg/event, right, t, worst')
        for k,X in R2.items(): print(f'{k:38s}',' | '.join('%4d %3d %5.2f %5.2f %3.0f%% t%4.1f %4.0f'%v if (v:=evm(X,H,s)) else '-' for s in S.values()))
    # by coin type, and in BULL markets for contrast
    Y=cool(np.nan_to_num(ob).astype(bool)&el&live[:,None]&~bear[:,None],48); i,j=np.nonzero(Y); print('RSI80 sell in BULL 24h avg %.2f%%'%(100*np.nanmean(RT[48][i,j])))
    Y=cool(ob&el&live[:,None]&bear[:,None],48); i,j=np.nonzero(Y); x=RT[48][i,j]; print({C[k]:(int((j==k).sum()),round(100*np.nanmean(x[j==k]),2)) for k in range(35)}); print('by year',{int(y):(int((yr[i]==y).sum()),round(100*np.nanmean(x[yr[i]==y]),2)) for y in np.unique(yr[i])})
