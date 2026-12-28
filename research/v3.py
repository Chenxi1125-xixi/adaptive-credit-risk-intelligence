"""Rolling retrospective credit-risk benchmark with simulated label embargo."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from xgboost import XGBClassifier
FEATURES=['loan_amnt','annual_inc','dti','fico_range_low','delinq_2yrs','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc','home_ownership','purpose','emp_length']
CAT=['home_ownership','purpose','emp_length']
def load(path):
    parts=[]
    for d in pd.read_csv(path,usecols=FEATURES+['issue_d','loan_status','term','application_type'],chunksize=100000):
        t=pd.to_datetime(d.issue_d,format='%b-%Y',errors='coerce'); d['month']=t.dt.year*12+t.dt.month-1
        d=d.loc[d.term.str.strip().eq('36 months') & d.application_type.eq('Individual') & d.loan_status.isin(['Fully Paid','Charged Off']) & t.dt.year.between(2007,2015)].copy()
        d['y']=d.loan_status.eq('Charged Off').astype(int)
        for c in set(FEATURES)-set(CAT): d[c]=pd.to_numeric(d[c].astype(str).str.rstrip('%'),errors='coerce')
        for c in CAT: d[c]=d[c].fillna('Missing').astype(str)
        parts.append(d[FEATURES+['month','y']])
    return pd.concat(parts,ignore_index=True)
def psi(a,b):
    edges=np.unique(np.quantile(a,np.linspace(0,1,11))); edges=np.r_[-np.inf,edges[1:-1],np.inf]
    p=np.histogram(a,edges)[0]/len(a); q=np.histogram(b,edges)[0]/len(b)
    p=np.maximum(p,1e-6); q=np.maximum(q,1e-6); return float(np.sum((q-p)*np.log(q/p)))
def fit(d,now,jobs,weighted=False):
    assert d.month.max()<=now-36
    prep=ColumnTransformer([('num',SimpleImputer(strategy='median',add_indicator=True),[c for c in FEATURES if c not in CAT]),('cat',OneHotEncoder(handle_unknown='ignore'),CAT)])
    m=make_pipeline(prep,XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.05,tree_method='hist',n_jobs=jobs,random_state=9120,eval_metric='logloss'))
    w=np.exp(-np.log(2)*(now-36-d.month)/24) if weighted else np.ones(len(d)); w=w/w.mean()
    m.fit(d[FEATURES],d.y,xgbclassifier__sample_weight=w); return m

def run(d,out,jobs):
    rows=[]; models={}; refs={}; last={}; initial=2013*12
    for now in range(initial,2016*12,3):
        eligible=d[d.month<=now-36]; test=d[d.month.between(now,now+2)]
        if eligible.y.nunique()<2 or test.y.nunique()<2: continue
        for policy in ['frozen','annual','quarterly','drift_triggered','recency_quarterly']:
            update=policy not in models
            drift=np.nan
            if not update:
                drift=psi(refs[policy],models[policy].predict_proba(test[FEATURES])[:,1]); update=(policy=='annual' and now-last[policy]>=12) or policy in ['quarterly','recency_quarterly'] or (policy=='drift_triggered' and drift>=.25)
            if update:
                models[policy]=fit(eligible,now,jobs,policy=='recency_quarterly'); last[policy]=now
                refs[policy]=models[policy].predict_proba(eligible[FEATURES])[:,1]
            p=models[policy].predict_proba(test[FEATURES])[:,1]; y=test.y.to_numpy(); f,t,_=roc_curve(y,p)
            # Fixed 70% approval scenario, retrospective ranking only; not actual lending profit.
            ix=np.argsort(p)[:int(.7*len(p))]; exposure=test.loan_amnt.to_numpy()[ix]; loss=np.sum(exposure*y[ix]*.6)
            rows.append(dict(quarter=f'{now//12}Q{(now%12)//3+1}',policy=policy,n=len(y),train_cutoff=int(now-36),last_fit=int(last[policy]),updated=int(update),score_psi=drift,auc=roc_auc_score(y,p),ap=average_precision_score(y,p),ks=max(t-f),brier=brier_score_loss(y,p),scenario_loss_per_approved_dollar=loss/exposure.sum()))
        pd.DataFrame(rows).to_csv(out/'quarterly_metrics.csv',index=False)
        print(now,flush=True)
    r=pd.DataFrame(rows); r.groupby('policy')[['auc','ap','ks','brier','scenario_loss_per_approved_dollar','updated']].agg({'auc':'mean','ap':'mean','ks':'mean','brier':'mean','scenario_loss_per_approved_dollar':'mean','updated':'sum'}).to_csv(out/'policy_summary.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',default='v3_results'); p.add_argument('--jobs',type=int,default=4); p.add_argument('--quick',action='store_true'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); d=load(a.data)
    if a.quick: d=d.groupby('month',group_keys=False).sample(frac=.05,random_state=9120)
    d.groupby('month').y.agg(['size','mean']).to_csv(out/'cohort_audit.csv'); run(d,out,a.jobs)
