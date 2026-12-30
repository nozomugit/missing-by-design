"""Train only on public training data; evaluate masked public validation targets."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import root_mean_squared_error,mean_absolute_error
from sklearn.linear_model import BayesianRidge
from threadpoolctl import threadpool_limits
P=Path(__file__).parent

def run(train,val,truth):
    features=[c for c in train if c not in ['id','target']]
    cols=features+['target']
    obs=train.target.notna()
    test=val[val.target.isna()].merge(truth,on='id',suffixes=('','_truth'))
    X=train[features]; Xt=test[features]; y=train.loc[obs,'target']
    preds={}
    preds['Global mean']=np.full(len(test),y.mean())
    preds['Global median']=np.full(len(test),y.median())
    preds['Group median']=test.group.map(train.groupby('group').target.median()).to_numpy()
    scale=StandardScaler().fit(train[cols])
    a=scale.transform(train[cols]); b=scale.transform(test[cols])
    for name,imp in [('KNN (k=15)',KNNImputer(n_neighbors=15,weights='distance')),('Iterative Bayesian ridge',IterativeImputer(estimator=BayesianRidge(),max_iter=15,random_state=7))]:
        imp.fit(a); preds[name]=scale.inverse_transform(imp.transform(b))[:,-1]
    mod=HistGradientBoostingRegressor(max_iter=220,max_leaf_nodes=24,l2_regularization=3,random_state=7).fit(X[obs],y)
    preds['Gradient boosting']=mod.predict(Xt)
    pred=np.empty(len(test))
    for g in [0,1]:
        o=obs & (train.group==g); ix=test.group==g
        mod=HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=15,l2_regularization=5,random_state=7).fit(X[o],train.loc[o,'target'])
        pred[ix]=mod.predict(Xt[ix])
    preds['Group-specific boosting']=pred
    yt=test.target_truth.to_numpy(); groups=test.group.to_numpy()
    rows=[]
    for name,p in preds.items():
        a,b=[root_mean_squared_error(yt[groups==g],p[groups==g]) for g in [0,1]]
        rows.append(dict(method=name,overall_rmse=root_mean_squared_error(yt,p),majority_rmse=a,minority_rmse=b,balanced_rmse=np.sqrt((a*a+b*b)/2),overall_mae=mean_absolute_error(yt,p),minority_mae=mean_absolute_error(yt[groups==1],p[groups==1])))
    return pd.DataFrame(rows).sort_values('balanced_rmse'),test,preds

if __name__=='__main__':
    with threadpool_limits(limits=2):
        tr=pd.read_csv(P/'train.csv'); va=pd.read_csv(P/'validation.csv'); y=pd.read_csv(P/'validation_truth.csv')
        results,test,preds=run(tr,va,y)
        results.to_csv(P/'benchmark_results.csv',index=False,float_format='%.6f')
        print(results.to_string(index=False))
        for split,d in [('train',tr),('validation',va)]:
            print(split,d.groupby('group').target.agg(['size','count']).assign(missing=lambda x:x['size']-x['count']))
