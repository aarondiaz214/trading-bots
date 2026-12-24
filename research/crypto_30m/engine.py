# Outcome test for the frozen rules. All choices below were written before any outcome was computed.
import numpy as np,pandas as pd,warnings
warnings.filterwarnings('ignore')
HOLD=[1,2,4,8,16,48]; HN=['30m','1h','2h','4h','8h','24h']; N=1440; mp=int(.95*N)
def loo_med(V,minn=8):
    n=np.isfinite(V).sum(1); S=np.sort(V,1); O=np.argsort(np.argsort(V,1),1); R=np.arange(len(V))[:,None]
    k=(n-1)[:,None]; a=np.maximum((k-1)//2,0); b=np.maximum(k//2,0)       # ranks in the reduced list
    fin=np.isfinite(V)
    pick=lambda q: S[R,np.minimum(q+((O<=q)&fin),V.shape[1]-1)]
    out=(pick(a)+pick(b))/2; m=np.where(fin,k,n[:,None])
    full=(S[R[:,0],np.maximum((n-1)//2,0)]+S[R[:,0],np.minimum(n//2,V.shape[1]-1)])/2
    out=np.where(fin,out,full[:,None]); out[m<minn]=np.nan; return out
def rules(c,h,l,zc=-4,sh=.5,k=8):
    D=lambda X:pd.DataFrame(X); lc=np.log(c); r=D(lc).diff().to_numpy(); m=loo_med(r)
    roll=lambda X:D(X).rolling(N,min_periods=mp).mean().to_numpy()
    lag=lambda X,q=1:np.vstack([np.full((q,X.shape[1]),np.nan),X[:-q]])
    sig=lag(D(r).rolling(N,min_periods=mp).std().to_numpy()); ok=np.isfinite(r)&np.isfinite(m)
    a=np.where(ok,r,np.nan); q=np.where(ok,m,np.nan)
    beta=lag((roll(a*q)-roll(a)*roll(q))/(roll(q*q)-roll(q)**2)); z=r/sig; share=beta*m/r
    ks=lc-lag(lc,k); k8=lc-lag(lc,8); k48=lc-lag(lc,48); o48=loo_med(k48); mk=D(m).rolling(k,min_periods=k).sum().to_numpy(); m8=D(m).rolling(8,min_periods=8).sum().to_numpy()
    lo=lag(D(l).rolling(k,min_periods=k).min().to_numpy()); el=np.isfinite(sig)&np.isfinite(beta)&np.isfinite(m)&np.isfinite(r)
    drop=z<=zc; B=drop&(share>=sh); S=el&(mk>0)&(ks<0)&(k48<0)&(k48<o48)&(c<lo)
    z8=D(z).rolling(8,min_periods=8).min().to_numpy()
    return dict(B1=B,S1=S,CS=drop&(share<sh),el=el,sig=sig,k8=k8,k48=k48,m8=m8,z8=z8)
def cool(X,cd=48):
    O=np.zeros_like(X)
    for j in range(X.shape[1]):
        last=-10**9
        for i in np.flatnonzero(X[:,j]):
            if i-last>=cd: O[i,j]=True; last=i
    return O
def match(Y,F,hour4,kind,rng,start):
    """returns event list (i,j) and list of control index arrays"""
    ev=[];ct=[]; W=45*48; n=len(Y)
    for j in range(Y.shape[1]):
        e=np.flatnonzero(Y[:,j]); 
        if not len(e): continue
        bad=~F['el'][:,j]; bad[:start]=True
        for i in e: bad[i:i+49]=True
        sg=F['sig'][:,j];k48=F['k48'][:,j];k8=F['k8'][:,j]/(sg*np.sqrt(8)); m8=F['m8'][:,j]; z8=F['z8'][:,j]
        for i in e:
            a,b=i+1,min(n,i+W+1)   # controls only AFTER the event: earlier ones carry the coming event in their own results
            if b-a<2: ev.append((i,j)); ct.append(np.array([],int)); continue
            g=~bad[a:b]&(np.abs(sg[a:b]/sg[i]-1)<=.2)
            if kind=='ord':
                g&=(hour4[a:b]==hour4[i]); v=k48[a:b]; q=np.nanpercentile(k48[max(0,i-W):i+1],[33.333,66.667]); t=np.digitize(v,q)==np.digitize(k48[i],q); g&=t&np.isfinite(v)
            elif kind=='B': g&=(np.abs(k8[a:b]-k8[i])<=.5)&(z8[a:b]>-4)
            elif kind=='S': g&=(np.abs(k8[a:b]-k8[i])<=.5)&(m8[a:b]<=0)
            w=np.flatnonzero(g)+a
            pk=[]                                    # first 5 matches, 24h apart: each is a stopping time, so no feedback from later prices
            for x in w:
                if not pk or x-pk[-1]>=48: pk.append(x)
                if len(pk)==5: break
            w=np.array(pk,int)
            ev.append((i,j)); ct.append(w)
    return np.array(ev),ct
def diffs(ev,ct,Rt,sgn):
    """Rt[h][i,j] simple forward return; event minus mean of controls"""
    E=np.array([Rt[:,i,j] for i,j in ev])*sgn; Cn=np.array([np.nanmean(Rt[:,w,j],1) if len(w) else np.full(len(Rt),np.nan) for (i,j),w in zip(ev,ct)])*sgn
    return E,Cn
def boot(X,block,B=10000,seed=1):
    """max-t over holds, resampling 4-week blocks. X events x holds"""
    ok=np.isfinite(X).all(1); X=X[ok]; u,b=np.unique(block[ok],return_inverse=True); K=len(u)
    s=np.zeros((K,X.shape[1])); np.add.at(s,b,X); n=np.bincount(b,minlength=K).astype(float)
    rng=np.random.default_rng(seed); w=rng.multinomial(K,np.ones(K)/K,size=B).astype(float); M=(w@s)/(w@n)[:,None]; mu=X.mean(0); se=M.std(0)
    t=mu/se; mx=((M-mu)/se).max(1); p=(1+(mx>=t.max()).sum())/(B+1)
    return dict(n=len(X),mu=mu,lo=np.percentile(M,2.5,0),hi=np.percentile(M,97.5,0),t=t,p=p,best=int(t.argmax()))
def load():
    import os
    R='/home/claude/r30/'; A='BTC ETH SOL XRP BNB DOGE ADA LINK AVAX LTC DOT TRX ATOM UNI BCH ETC FIL NEAR XLM AAVE'.split(); Bb='APT ARB OP SUI SHIB PEPE ALGO VET SAND EOS XTZ TON ICP INJ RUNE'.split(); C=A+Bb
    raw={c:pd.read_pickle(f'{R}c30/{c}.pkl').set_index('b30') for c in C}
    idx=np.arange(min(d.index.min() for d in raw.values()),max(d.index.max() for d in raw.values())+1)
    return C,idx,{k:np.column_stack([raw[c][k].reindex(idx) for c in C]) for k in 'ohlc'}
