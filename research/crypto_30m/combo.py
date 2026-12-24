import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from fix import *
print('BTC>200d filter with stops, raw'); K=d200>0
for t,y in (('no stop',base),*[(f'stop {s:.0%}',stop(s)[0]) for s in(.08,.10,.15,.20)]):
    show(t,y,K); 
m=(J_<20)&K&ok; print('episodes above 200d main:',ep(I[m]),' below:',ep(I[(J_<20)&~K&ok])); 
D=pd.Series(base[m],index=T[I[m]].date); g=D.groupby(level=0).sum(); print('above, without best 10 days %.2f%%'%(100*D[~D.index.isin(g.nlargest(10).index)].mean()))
for cn in('BTC','ETH','SOL','XRP'): k=C.index(cn); a=(J_==k)&ok; print(cn,'above n%d %.2f%% win %.0f | below n%d %.2f%% win %.0f'%((a&K).sum(),100*base[a&K].mean(),100*(base[a&K]>0).mean(),(a&~K).sum(),100*base[a&~K].mean(),100*(base[a&~K]>0).mean()))
