# INPUT-ONLY signal counter. It never computes a price change after a signal.
import glob,os,json,numpy as np,pandas as pd,warnings
warnings.filterwarnings('ignore')
R='/home/claude/r30/'
A='BTC ETH SOL XRP BNB DOGE ADA LINK AVAX LTC DOT TRX ATOM UNI BCH ETC FIL NEAR XLM AAVE'.split()
B='APT ARB OP SUI SHIB PEPE ALGO VET SAND EOS XTZ TON ICP INJ RUNE'.split()
C=A+B; N=1440
raw={c:pd.read_pickle(f'{R}c30/{c}.pkl').set_index('b30') for c in C}
idx=np.arange(min(d.index.min() for d in raw.values()),max(d.index.max() for d in raw.values())+1)
P={k:pd.DataFrame({c:raw[c][k].reindex(idx) for c in C}) for k in('o','h','l','c')}
c_,h_,l_=P['c'],P['h'],P['l']
r=np.log(c_/c_.shift(1))
def med_others(X,minn=8):
    V=X.to_numpy(); out=np.full(V.shape,np.nan)
    for j in range(V.shape[1]):
        W=np.delete(V,j,1); n=np.isfinite(W).sum(1); m=np.nanmedian(W,1); m[n<minn]=np.nan; out[:,j]=m
    return pd.DataFrame(out,index=X.index,columns=X.columns)
m=med_others(r)
mp=int(.95*N)
sig=r.rolling(N,min_periods=mp).std().shift(1)
both=r.notna()&m.notna(); rr=r.where(both); mm=m.where(both)
roll=lambda X:X.rolling(N,min_periods=mp).mean()
beta=((roll(rr*mm)-roll(rr)*roll(mm))/(roll(mm*mm)-roll(mm)**2)).shift(1)
z=r/sig; share=beta*m/r
drop=(z<=-4)
B1raw=drop&(share>=.5)
CSraw=drop&(share<.5)
m8=m.rolling(8,min_periods=8).sum(); k8=np.log(c_/c_.shift(8)); k48=np.log(c_/c_.shift(48)); o48=med_others(k48)
low8=l_.rolling(8,min_periods=8).min().shift(1)
elig=sig.notna()&beta.notna()&m.notna()
S1raw=elig&(m8>0)&(k8<0)&(k48<0)&(k48<o48)&(c_<low8)
tr=pd.DataFrame(np.maximum.reduce([(h_-l_).to_numpy(),(h_-c_.shift(1)).abs().to_numpy(),(l_-c_.shift(1)).abs().to_numpy()]),index=h_.index,columns=h_.columns)
atr=tr.rolling(48,min_periods=46).mean().shift(1); low48=l_.rolling(48,min_periods=48).min().shift(1)
def s2(j,limit=8):
    cl,hi,lo,L48,AT,el=(X.iloc[:,j].to_numpy() for X in(c_,h_,l_,low48,atr,elig)); out=np.zeros(len(cl),bool); b=0; n=len(cl)
    while b<n:
        if not(el[b] and cl[b]<L48[b] and np.isfinite(AT[b])): b+=1; continue
        L=L48[b]; tol=.25*AT[b]; mn=lo[b]; touch=-1; k=b+1; hit=-1
        while k<n:
            if not np.isfinite(cl[k]) or cl[k]>L: break
            if touch>=0 and k<=touch+limit and cl[k]<mn: hit=k; break
            if touch>=0 and k>touch+limit: break
            if touch<0:
                if k>b+8: break
                if hi[k]>=L-tol: touch=k
            mn=min(mn,lo[k]); k+=1
        if hit>=0: out[hit]=True; b=hit+1
        else: b+=1
    return out
S2raw=pd.DataFrame({c:s2(j) for j,c in enumerate(C)},index=idx)
def cool(X,cd=48):
    V=X.to_numpy(); O=np.zeros_like(V)
    for j in range(V.shape[1]):
        last=-10**9
        for i in np.flatnonzero(V[:,j]):
            if i-last>=cd: O[i,j]=True; last=i
    return pd.DataFrame(O,index=X.index,columns=X.columns)
T=pd.to_datetime((idx+1)*1800,unit='s')    # candle close time
start=pd.Timestamp('2021-01-01'); keep=T>start
btc=c_['BTC'].ffill(); b30=btc/btc.shift(1440)-1
reg=np.where(b30>=.10,'bull',np.where(b30<=-.10,'bear','sideways')); reg=np.where(b30.isna(),'n/a',reg)
bs=sig['BTC']; bmed=bs.rolling(48*365,min_periods=48*60).median(); vol=np.where(bs>=bmed,'high','low'); vol=np.where(bmed.isna()|bs.isna(),'n/a',vol)
def episodes(ii):
    e=[];s=-10**9;q=-1
    for i in ii:
        if i-s>48: s=i;q+=1
        e.append(q)
    return np.array(e)
ev=[];
for nm,X in(('B1',B1raw),('S1',S1raw),('S2',S2raw),('drop_coin_specific',CSraw),('drop_all',drop&share.notna())):
    Y=cool(X).to_numpy()&keep[:,None]; i,j=np.nonzero(Y)
    d=pd.DataFrame(dict(rule=nm,i=i,coin=[C[q] for q in j],time=T[i],regime=reg[i],vol=vol[i])); d=d.sort_values('i'); d['episode']=episodes(d.i.to_numpy()); ev.append(d)
E=pd.concat(ev,ignore_index=True); E['set']=np.where(E.coin.isin(A),'A','B'); E['year']=E.time.dt.year; E['month']=E.time.dt.strftime('%Y-%m')
E.to_csv(R+'signal_counts_events.csv',index=False)
el=elig.to_numpy()&keep[:,None]; exp=pd.Series(el.sum(0)/48/365.25,index=C)
if __name__=='__main__':
    pd.set_option('display.width',220,'display.max_rows',200,'display.max_columns',40)
    print('candles',idx.size,T[0],T[-1],'coin-years eligible A %.1f B %.1f'%(exp[A].sum(),exp[B].sum()))
    for nm in('B1','S1','S2','drop_coin_specific','drop_all'):
        for st in('A','B'):
            d=E[(E.rule==nm)&(E.set==st)]; ep=len(set(episodes(d.i.to_numpy()))) if len(d) else 0
            print(nm,st,'signals',len(d),'episodes',ep,'days',d.time.dt.date.nunique(),'months',d.month.nunique(),'per coin-year %.1f'%(len(d)/exp[A if st=='A' else B].sum()))
    ct=E[E.rule.isin(['B1','S1','S2'])].groupby(['coin','rule']).size().unstack(fill_value=0); ct['years']=exp.round(1); print(ct.reindex(C).to_string())
    print(E[E.set=='A'].groupby(['year','rule']).size().unstack(fill_value=0).to_string())
    def rate(col,lab):
        for nm in('B1','S1','S2'):
            d=E[(E.rule==nm)&(E.set=='A')]; tot=el[:,:20]
            o={}
            for v in pd.unique(lab[keep]):
                x=tot[(lab==v)].sum()/48/365.25
                o[v]=(int((d[col]==v).sum()),round(x,1),round((d[col]==v).sum()/x,1) if x else None)
            print(col,nm,o)
    rate('regime',reg); rate('vol',vol)
    for nm in('B1','S1','S2'):
        d=E[(E.rule==nm)&(E.set=='A')]; mm_=d.month.value_counts(); allm=pd.period_range('2021-01','2026-12',freq='M').astype(str); z0=mm_.reindex(allm,fill_value=0)
        dd=d.time.dt.date.value_counts()
        print(nm,'months with none',int((z0==0).sum()),'median/month',z0.median(),'max',z0.max(),z0.idxmax(),'| busiest 10 days share %.0f%%'%(100*dd.head(10).sum()/len(d)),dd.head(3).to_dict(),'| coins per episode mean %.1f'%(len(d)/d.episode.nunique()),'top month share')
    print(E[(E.set=='A')&E.rule.isin(['B1','S1','S2'])].groupby(['month','rule']).size().unstack(fill_value=0).T.to_string())
    print('median vol sigma% by coin',(sig[keep].median()*100).round(2).to_dict())
