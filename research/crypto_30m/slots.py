from engine import *
exec(open('money.py').read().split("for tag,cols in")[0].split("import *",1)[1])
def slots(cols,nm='B1',sg=1,cost=.003,since=None):
    d=get(nm,cols,5,sg); K=len(cols); c=P['c']; pnl=np.zeros(len(idx))
    for i,j in zip(d.i,d.j):
        p=c[i:i+49,j]; 
        if len(p)<49: continue
        p=pd.Series(p).ffill().to_numpy(); q=sg*(p/p[0]-1); pnl[i+1:i+49]+=np.diff(q)/K; pnl[i+1]-=cost/K
    s=pd.Series(pnl,index=T); s=s[s.index>='2021-01-01']; eq=1+s.cumsum(); dd=(eq-eq.cummax()).min()
    print(nm,K,'fixed stake per coin: total %.0f%%'%(100*(eq.iloc[-1]-1)),'worst drop %.0f%% of account'%(100*dd),'by year',(100*s.groupby(s.index.year).sum()).round(0).to_dict())
slots(list(range(20)));slots(V);slots(list(range(20,35)));slots(list(range(20)),'S1',-1)
