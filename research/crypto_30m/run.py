from engine import *; import json
C,idx,P=load(); c,h,l=P['c'],P['h'],P['l']; hour4=((idx+1)*1800//14400)%6; start=int(np.searchsorted((idx+1)*1800,1609459200))+1; block=(idx*1800)//(28*86400)
T=(idx+1)*1800*1000; yr=pd.to_datetime(T,unit='ms').year.to_numpy()
Q=[]; Z=[np.load(f'c1/{x}.npz') for x in C]
def fwd(delay):
    R=np.full((6,len(idx),35),np.nan); 
    for j,z in enumerate(Z):
        def px(tm):
            k=np.searchsorted(z['t'],tm); k2=np.minimum(k,len(z['t'])-1); v=z['o'][k2].astype(float); v[(k>=len(z['t']))|(z['t'][k2]-tm>300000)]=np.nan; return v
        p0=px(T+delay*60000)
        for q,H in enumerate(HOLD): R[q,:,j]=px(T+delay*60000+H*1800000)/p0-1
    return R
R0=fwd(0); R5=fwd(5); np.save('R0.npy',R0)
b30=pd.Series(c[:,0]).ffill(); b30=(b30/b30.shift(1440)-1).to_numpy(); reg=np.where(b30>=.1,'bull',np.where(b30<=-.1,'bear','sideways'))
def barrier(i,j,sg,U,k):
    z=Z[j]; a=np.searchsorted(z['t'],T[i]); b=np.searchsorted(z['t'],T[i]+86400000)
    if b-a<1300: return np.nan
    p=z['o'][a]; hi=z['h'][a:b]/p-1; lo=z['l'][a:b]/p-1; f,ad=(hi,-lo) if sg>0 else (-lo,hi)
    w=np.argmax(f>=k*U) if (f>=k*U).any() else 10**9; s=np.argmax(ad>=U) if (ad>=U).any() else 10**9
    return np.nan if w==s==10**9 else float(w<s)
F=rules(c,h,l); out={}
def show(tag,nm,cols,sg,kind='ord',FF=None,mask=None,Rt=R0,detail=False,seed=11):
    FF=FF or F; Y=cool(FF[nm]); Y[:start]=False; keep=np.zeros(35,bool); keep[cols]=True; Y[:,~keep]=False
    if mask is not None: Y&=mask[:,None]
    ev,ct=match(Y,FF,hour4,kind,np.random.default_rng(1),start); e,k=diffs(ev,ct,Rt,sg); d=e-k; b=boot(d,block[ev[:,0]],10000,seed); be=boot(e,block[ev[:,0]],10000,seed)
    ok=np.isfinite(e).all(1)
    o=dict(events=int(len(ev)),matched=b['n'],raw_bps=(be['mu']*1e4).round(1).tolist(),raw_lo=(be['lo']*1e4).round(1).tolist(),raw_hi=(be['hi']*1e4).round(1).tolist(),win=(100*(e[ok]>0).mean(0)).round(1).tolist(),ctlwin=(100*np.nanmean(np.where(np.isfinite(k),k>0,np.nan),0)).round(1).tolist(),median_bps=(np.nanmedian(e,0)*1e4).round(1).tolist(),edge_bps=(b['mu']*1e4).round(1).tolist(),edge_lo=(b['lo']*1e4).round(1).tolist(),edge_hi=(b['hi']*1e4).round(1).tolist(),edge_med=(np.nanmedian(d,0)*1e4).round(1).tolist(),p=round(b['p'],4),best=HN[b['best']])
    out[tag]=o; print('\n##',tag); [print('  ',a,v) for a,v in o.items()]
    if detail:
        y=yr[ev[:,0]]; print('   raw by year @4h,24h',{int(q):(round(np.nanmean(e[y==q,3])*1e4,1),round(np.nanmean(e[y==q,5])*1e4,1)) for q in np.unique(y)}); print('   edge by year @4h,24h',{int(q):(round(np.nanmean(d[y==q,3])*1e4,1),round(np.nanmean(d[y==q,5])*1e4,1)) for q in np.unique(y)})
        g=reg[ev[:,0]]; print('   raw by regime @4h,24h',{q:(round(np.nanmean(e[g==q,3])*1e4,1),round(np.nanmean(e[g==q,5])*1e4,1)) for q in np.unique(g)})
        print('   coins with positive edge',[int(sum(np.nanmean(d[ev[:,1]==j,x])>0 for j in cols)) for x in range(6)],'of',len(cols))
        U=F['sig'][ev[:,0],ev[:,1]]*np.sqrt(8)
        for q in (1,2,5):
            v=np.array([barrier(i,j,sg,u,q) for (i,j),u in zip(ev,U)]); print(f'   +{q}U before -1U: {100*np.nanmean(v):.1f}% (fair {100/(1+q):.1f}%) n={np.isfinite(v).sum()}')
        n=e[ok]-.003; print('   net after .30%: avg bps',(n.mean(0)*1e4).round(1).tolist(),'win%',(100*(n>0).mean(0)).round(1).tolist(),'profit factor',[round(n[n[:,x]>0,x].sum()/-n[n[:,x]<0,x].sum(),2) for x in range(6)],'net .20%',((e[ok]-.002).mean(0)*1e4).round(1).tolist())
        pd.DataFrame(np.c_[ev,e]).to_csv(f'ev_{tag}.csv',index=False)
A=list(range(20)); B=list(range(20,35))
if __name__=='__main__':
    for nm,sg in(('B1',1),('S1',-1)):
        show(nm+'_main',nm,A,sg,detail=True); show(nm+'_unopened',nm,B,sg,detail=True); show(nm+'_delay5',nm,A,sg,Rt=R5); show(nm+'_strict',nm,A,sg,kind=nm[0])
    show('drop_coin_only','CS',A,1)
    for tag,kw in (('z-3',dict(zc=-3)),('z-5',dict(zc=-5)),('share.4',dict(sh=.4)),('share.6',dict(sh=.6))): show('B1_'+tag,'B1',A,1,FF=rules(c,h,l,**kw))
    for k in(6,12): show(f'S1_look{k}','S1',A,-1,FF=rules(c,h,l,k=k))
    json.dump(out,open('results.json','w'),indent=1)
