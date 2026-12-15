import numpy as np, pandas as pd
from lifelines import CoxPHFitter, WeibullAFTFitter
from pathlib import Path
rng=np.random.default_rng(73918)
n=1800
x=rng.normal(size=n); z=rng.integers(0,2,n)
T=(-np.log(rng.uniform(size=n))/(0.007*np.exp(.8*x-.5*z)))**(1/1.25)
C=rng.exponential(30,size=n)+.01
frame=pd.DataFrame({'time':np.minimum(T,C),'event':(T<=C).astype(int),'x':x,'z':z})
train=frame.iloc[:1200]; test=frame.iloc[1200:].copy()
cox=CoxPHFitter().fit(train,'time','event'); aft=WeibullAFTFitter().fit(train,'time','event')
grid=np.arange(2,102,2,dtype=float)
Path('/generated/curves').mkdir(parents=True)
pd.DataFrame({'id':range(1,601),'time':test.time.map(lambda v:format(v,'.8f')),'event':test.event}).to_csv('/generated/test.csv',index=False)
for name,model in [('cox',cox),('weibull',aft)]:
    v=model.predict_survival_function(test[['x','z']],times=grid).to_numpy().T
    if name == 'weibull': v = v**2
    v[:80]=np.maximum(.1,np.round(v[:80],1))
    with open('/generated/curves/'+name+'.csv','w') as f:
        f.write('id,'+','.join(format(t,'.1f') for t in grid)+'\n')
        for i,row in enumerate(v,1): f.write(str(i)+','+','.join(format(s,'.12f') for s in row)+'\n')
