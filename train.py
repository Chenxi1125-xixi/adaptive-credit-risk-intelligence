"""Train an illustrative, historical PD scorer. No rejected-loan outcomes are available."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score,brier_score_loss
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
NUM=['loan_amnt','annual_inc','dti','fico_range_low','delinq_2yrs','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc']
CAT=['home_ownership','purpose','emp_length']; F=NUM+CAT

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--jobs',type=int,default=4); p.add_argument('--quick',action='store_true'); a=p.parse_args(); parts=[]
 for d in pd.read_csv(a.data,usecols=F+['issue_d','loan_status','term','application_type'],chunksize=100000):
  t=pd.to_datetime(d.issue_d,format='%b-%Y',errors='coerce'); d['year']=t.dt.year
  d=d[d.term.str.strip().eq('36 months') & d.application_type.eq('Individual') & d.loan_status.isin(['Fully Paid','Charged Off']) & d.year.between(2007,2015)].copy()
  d['y']=d.loan_status.eq('Charged Off').astype(int)
  for c in NUM: d[c]=pd.to_numeric(d[c].astype(str).str.rstrip('%'),errors='coerce')
  for c in CAT: d[c]=d[c].fillna('Missing').astype(str)
  if a.quick: d=d.sample(frac=.1,random_state=42)
  parts.append(d[F+['year','y']])
 d=pd.concat(parts); tr=d[d.year<=2011]; te=d[d.year==2015]; out=Path(__file__).parent/'models'; out.mkdir(exist_ok=True); rows=[]
 for name,m in [('XGB',XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.05,n_jobs=a.jobs,random_state=42)),('LGBM',LGBMClassifier(n_estimators=150,max_depth=3,num_leaves=8,learning_rate=.05,n_jobs=a.jobs,verbosity=-1,random_state=42))]:
  prep=ColumnTransformer([('num',SimpleImputer(strategy='median',add_indicator=True),NUM),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
  pipe=Pipeline([('prep',prep),('model',m)]); pipe.fit(tr[F],tr.y); prob=pipe.predict_proba(te[F])[:,1]; joblib.dump(pipe,out/f'{name}.joblib'); rows.append(dict(model=name,train_n=len(tr),test_n=len(te),auc=roc_auc_score(te.y,prob),brier=brier_score_loss(te.y,prob),quick=a.quick))
 pd.DataFrame(rows).to_csv(out/'scorer_metrics.csv',index=False); print(rows)
if __name__=='__main__': main()
