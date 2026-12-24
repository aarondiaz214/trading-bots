import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from fix import *
D2=pd.Series(c[:,0]).ffill(); a200=(D2/D2.rolling(9600,min_periods=4800).mean()-1).to_numpy()
R=np.load('R0.npy',mmap_mode='r')[5]
hour4=((idx+1)*1800//14400)%6; blk=(idx*1800)//(28*86400)
for t,mask in(('above 200d',a200>0),('below 200d',a200<=0)):
    print(t,'ANY random 24h, main coins: %.2f%%'%(100*np.nanmean(R[(mask)&(np.arange(len(idx))>=start)][:,:20])),end=' | ')
    Z=np.zeros_like(Y); s=W1&main&mask[i]; Z[i[s],j[s]]=True; FF=dict(F); FF['el']=F['el']&mask[:,None]
    ev,ct=match(Z,FF,hour4,'ord',np.random.default_rng(1),start); e_,k_=diffs(ev,ct,np.array(R)[None],1); b=boot(e_-k_,blk[ev[:,0]]); print('BUY beats matched moments in the SAME regime by %.2f%% [%.2f, %.2f] p %.4f'%(100*b['mu'][0],100*b['lo'][0],100*b['hi'][0],b['p']))
# one vote per market event instead of per signal
for t,s in(('all',np.ones(n,bool)),('above 200d',d200>0),('below 200d',d200<=0)):
    m=(J_<20)&ok&s; q=pd.DataFrame(dict(i=I[m],b=base[m])).sort_values('i'); q['e']=episodes=np.cumsum(np.r_[1,0*q.i.to_numpy()[1:]]) ; ee=[];st=-10**9;k=-1
    for a in q.i:
        if a-st>48: st=a;k+=1
        ee.append(k)
    g=q.assign(e=ee).groupby('e').b.mean(); print('event-weighted',t,'%.2f%% win %.0f%% events %d t=%.2f'%(100*g.mean(),100*(g>0).mean(),len(g),g.mean()/g.std()*len(g)**.5))
