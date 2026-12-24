import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from wave import *
I=i[W1];J_=j[W1];Yr=yr[W1]; e=o[I+1,J_]; n=len(I); k48=np.arange(1,49)
Lo=np.array([l[a+1:a+49,b] if a+50<len(idx) else np.full(48,np.nan) for a,b in zip(I,J_)]); Op=np.array([o[a+1:a+49,b] if a+50<len(idx) else np.full(48,np.nan) for a,b in zip(I,J_)]); base=X['time24'][W1]
def stop(s):   # stop fills at the stop price, or at the open if price gapped through it
    lv=e*(1-s) if np.isscalar(s) else e*(1-s); H=Lo<=lv[:,None]; hit=H.any(1); f=H.argmax(1); px=np.minimum(lv,Op[np.arange(n),f]); return np.where(hit,px/e-1,base),hit
mae=np.nanmin(Lo,1)/e-1; ok=np.isfinite(base)
print('worst dip inside the 24h, winners: median %.1f%% 90th pct %.1f%%; losers median %.1f%%'%(100*np.median(mae[ok&(base>0)]),100*np.percentile(mae[ok&(base>0)],10),100*np.median(mae[ok&(base<=0)])))
U=e*0+F['sig'][I,J_]*np.sqrt(8); grp={'21-23 main':(J_<20)&(Yr<=2023),'24-26 main':(J_<20)&(Yr>=2024),'other15':J_>=20,'2022 all':Yr==2022}
def show(t,y,keep=None):
    s=f'{t:24s}'
    for g,m in grp.items():
        m=m&ok&(keep if keep is not None else True); x=y[m]; s+=f' | {g}: {100*x.mean():5.2f}% win {100*(x>0).mean():.0f} worst {100*x.min():.0f} n{m.sum()}' if m.sum() else f' | {g}: -'
    print(s)
print('RAW chart moves, no fees'); show('no stop',base)
for s in(.05,.08,.10,.12,.15,.20): show(f'stop {s:.0%}',stop(s)[0])
for q in(2,3,4,6): show(f'stop {q}U (typical 4h moves)',stop(q*U)[0])
B=pd.Series(c[:,0]).ffill(); r30=(B/B.shift(1440)-1).to_numpy()[I]; d200=(B/B.rolling(9600,min_periods=4800).mean()-1).to_numpy()[I]; d50=(B/B.rolling(2400,min_periods=1200).mean()-1).to_numpy()[I]; d7=(B/B.shift(336)-1).to_numpy()[I]
for t,kp in(('BTC above 200-day avg',d200>0),('BTC below 200-day avg',d200<=0),('BTC above 50-day avg',d50>0),('BTC below 50-day avg',d50<=0),('BTC 30d > -10%',r30>-.1),('BTC 30d <= -10%',r30<=-.1),('BTC 30d > -20%',r30>-.2),('BTC 30d <= -20%',r30<=-.2)): show(t,base,kp)
q=pd.DataFrame(dict(m=T[I].strftime('%Y-%m'),b=base,d=T[I].strftime('%m-%d'),y=Yr))[Yr==2022]; print(q.groupby('m').b.agg(['size','mean','min']).mul([1,100,100]).round(1).T.to_string()); print(q.groupby(['m','d']).b.agg(['size','mean']).query('size>=8').mul([1,100]).round(1).sort_values('mean').head(8).T.to_string())
