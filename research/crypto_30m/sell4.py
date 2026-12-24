import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): 
    from sell3 import *
s7=st(336)
S={'main 21-23':main&(yr<=2023)[:,None],'main 24-26':main&(yr>=2024)[:,None],'other 15':np.broadcast_to(~main,c.shape)}
ms72=np.nanmedian(s72,1)[:,None]; r2=lambda a:np.nan_to_num(a).astype(bool)
cr=lambda k:(rsi>=k)&(lag(rsi,1)<k)
R4={}
for k in(55,60,65,70): R4[f'RSI>={k}, coin 72h fall >=1']=(rsi>=k)&(s72<=-1)
for f in(.5,1.5,2): R4[f'RSI>=60, coin 72h fall >={f}']=(rsi>=60)&(s72<=-f)
R4['RSI>=60, coin AND market 72h fall >=1']=(rsi>=60)&(s72<=-1)&(ms72<=-1)
R4['RSI>=60, coin fell, market did not']=(rsi>=60)&(s72<=-1)&(ms72>-1)
R4['RSI>=60, 7-day fall >=1']=(rsi>=60)&(s7<=-1)
R4['any time coin 72h fall >=1 (no bounce)']=(s72<=-1)
R4['RSI<=40, coin 72h fall >=1 (no bounce)']=(rsi<=40)&(s72<=-1)
R4['SAME RULE IN BULL MARKET']=None
if __name__=='__main__':
    for H in(16,48,96):
        RT.setdefault(H,ret(H)); print(f'\nhold {H//2}h: per signal | first candle')
        for k,X in R4.items():
            rg=bear if X is not None else ~bear; X=X if X is not None else (rsi>=60)&(s72<=-1)
            Y=cool(r2(X)&el&live[:,None]&rg[:,None],48); s_=[]
            for m_ in S.values(): i,j=np.nonzero(Y&m_); x=RT[H][i,j]; q=np.isfinite(x); s_.append(f'{q.sum():5d} {100*x[q].mean():5.2f}% ; {T_(first(i[q],x[q]))}')
            print(f'{k:42s}',' | '.join(s_))
    Y=cool(r2(R4['RSI>=60, coin 72h fall >=1'])&el&live[:,None]&bear[:,None],48); i,j=np.nonzero(Y); x=RT[48][i,j]; q=np.isfinite(x); i,j,x=i[q],j[q],x[q]
    print('by year',{int(y):(int((yr[i]==y).sum()),round(100*x[yr[i]==y].mean(),2)) for y in np.unique(yr[i])},'majors',{C[k]:(int((j==k).sum()),round(100*x[j==k].mean(),2)) for k in range(4)})
    H_=np.array([np.nanmax(h[a+1:a+49,b])/o[a+1,b]-1 for a,b in zip(i,j)])
    for s in(.05,.08,.10,.15,.20): print('stop',s,'avg %.2f%% worst %.0f%% hit %.0f%%'%(100*np.where(H_>=s,-s,x).mean(),100*np.where(H_>=s,-s,x).min(),100*(H_>=s).mean()))
    blk=(idx*1800)//(28*86400); b=boot(x[:,None],blk[i]); print('block-resampled 24h avg %.2f%% [%.2f, %.2f] p %.3f'%(100*b['mu'][0],100*b['lo'][0],100*b['hi'][0],b['p']))
