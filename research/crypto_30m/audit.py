# Independent audit: shares NO code with engine.py/run.py. Reads candles, uses the frozen signal list, recomputes each trade.
import pandas as pd,numpy as np,json
E=pd.read_csv('signal_counts_events.csv',parse_dates=['time']); E=E[(E.rule=='B1')]
A='BTC ETH SOL XRP BNB DOGE ADA LINK AVAX LTC DOT TRX ATOM UNI BCH ETC FIL NEAR XLM AAVE'.split()
out=[]
for c,g in E.groupby('coin'):
    d=pd.read_pickle(f'c30/{c}.pkl'); o=dict(zip(pd.to_datetime(d.b30*1800,unit='s'),d.o))
    for t in g.time:
        a,b=o.get(t),o.get(t+pd.Timedelta(hours=24)); out.append((c,t,a,b))
T=pd.DataFrame(out,columns=['coin','entry','buy','sell']); T['ret']=T.sell/T.buy-1; M=T[T.coin.isin(A)].dropna()
n=M.ret-.003; print('signals',len(T[T.coin.isin(A)]),'priced',len(M),'net avg %.3f%%'%(100*n.mean()),'win %.1f%%'%(100*(n>0).mean()),'PF %.2f'%(n[n>0].sum()/-n[n<0].sum()))
D=M.ret.groupby(M.entry.dt.year).agg(['mean','size']); D['mean']=(D['mean']-.003)*100; print(D.round(2).T.to_string())
import sys; sys.path.insert(0,'.')
R=np.load('R0.npy',mmap_mode='r')[5]; from engine import load; C,idx,P=load(); pos={pd.Timestamp((int(b)+1)*1800,unit='s'):k for k,b in enumerate(idx)}
e=np.array([R[pos[t],C.index(c)] for c,t in zip(M.coin,M.entry)]); print('max difference from first test, %% points: %.5f'%(100*np.nanmax(np.abs(e-M.ret.to_numpy()))), 'missing in one only',int(np.isnan(e).sum()))
T.to_csv('buy_trades.csv',index=False); s=M[M.coin.isin(['BTC','ETH','SOL','LINK'])&(M.entry>'2022-01-01')].sample(6,random_state=42).sort_values('entry'); print(s.to_string())
