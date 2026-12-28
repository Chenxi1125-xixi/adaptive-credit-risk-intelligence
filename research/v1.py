"""P9120: XGBoost under distribution shift. Python 3.10+.
Run: python P9120_xgboost_project.py --data accepted_2007_to_2018Q4.csv.gz
Outputs CSV tables and PNG figures. No rejected applications are labeled.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, brier_score_loss, log_loss
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier

SEED=9120
NUM=['loan_amnt','annual_inc','dti','fico_range_low','delinq_2yrs','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc']
CAT=['home_ownership','purpose','emp_length']
FEATURES=NUM+CAT+['loan_to_income','credit_age_months']
META=['issue_d','loan_status','term','application_type','earliest_cr_line','last_pymnt_d']

def model(seed=SEED, **kw):
    params=dict(n_estimators=180,max_depth=3,learning_rate=.05,subsample=.85,colsample_bytree=.85,reg_lambda=5,objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=4,random_state=seed)
    params.update(kw)
    return XGBClassifier(**params)

def rf(seed=SEED):
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=150,max_depth=12,min_samples_leaf=20,max_features="sqrt",n_jobs=4,random_state=seed))

def metrics(y,p):
    fpr,tpr,_=roc_curve(y,p)
    return dict(auc=roc_auc_score(y,p),ks=max(tpr-fpr),ap=average_precision_score(y,p),brier=brier_score_loss(y,p),logloss=log_loss(y,p),observed=np.mean(y),predicted=np.mean(p))

def recalibrate(p,y,q):
    z=lambda v:logit(np.clip(v,1e-6,1-1e-6)).reshape(-1,1)
    lr=LogisticRegression(C=1e4).fit(z(p),y)
    return lr.predict_proba(z(q))[:,1]

def domain_weights(x,z):
    # Equal domain priors; density ratio estimated without target outcomes.
    rng=np.random.default_rng(SEED); n=min(len(x),len(z),30000)
    a=x[rng.choice(len(x),n,replace=False)]; b=z[rng.choice(len(z),n,replace=False)]
    d=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=500))
    d.fit(np.vstack([a,b]),np.r_[np.zeros(n),np.ones(n)])
    p=np.clip(d.predict_proba(x)[:,1],.01,.99); w=np.clip(p/(1-p),.1,10)
    return w/w.mean()

def psi(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    edges=np.unique(np.nanquantile(a,[.1,.2,.3,.4,.5,.6,.7,.8,.9])) if np.isfinite(a).any() else []
    edges=np.r_[-np.inf,edges,np.inf]
    def counts(v):
        c=np.r_[np.histogram(v[np.isfinite(v)],edges)[0],np.sum(~np.isfinite(v))]+.5
        return c/c.sum()
    p,q=counts(a),counts(b); return np.sum((q-p)*np.log(q/p))

def load(path,out):
    parts=[]; audits=[]
    for d in pd.read_csv(path,usecols=NUM+CAT+META,chunksize=100000,low_memory=False):
        d['date']=pd.to_datetime(d.issue_d,format='%b-%Y',errors='coerce'); d['year']=d.date.dt.year
        d=d[d.term.astype(str).str.strip().eq('36 months') & d.application_type.eq('Individual') & d.year.notna()].copy()
        audits.append(d.groupby(['year','loan_status']).size())
        d=d[d.year.between(2007,2015)&d.loan_status.isin(['Fully Paid','Charged Off'])].copy()
        for c in NUM: d[c]=pd.to_numeric(d[c].astype(str).str.rstrip('%'),errors='coerce')
        d['loan_to_income']=d.loan_amnt/d.annual_inc.where(d.annual_inc>0)
        e=pd.to_datetime(d.earliest_cr_line,format='%b-%Y',errors='coerce'); d['credit_age_months']=(d.date.dt.year-e.dt.year)*12+d.date.dt.month-e.dt.month
        d.loc[d.credit_age_months<0,'credit_age_months']=np.nan
        d['y']=d.loan_status.eq('Charged Off').astype(int)
        parts.append(d[['year','y']+FEATURES])
    pd.concat(audits,axis=0).groupby(level=[0,1]).sum().unstack(fill_value=0).to_csv(out/'cohort_status.csv')
    return pd.concat(parts,ignore_index=True)

def real(path,out):
    d=load(path,out); d.groupby('year').y.agg(['size','mean']).to_csv(out/'cohort_summary.csv')
    # Retrospective origination cohorts, NOT a live backtest. 2015 cutoff reduces censoring.
    groups=[d[d.year<=2012],d[d.year==2013],d[d.year==2014],d[d.year==2015]]
    if min(map(len,groups))==0: raise ValueError('Empty cohort; inspect cohort_status.csv')
    tr,va,ad,te=groups
    prep=ColumnTransformer([('num','passthrough',[c for c in FEATURES if c not in CAT]),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
    x=prep.fit_transform(tr[FEATURES]); v,a,t=[prep.transform(g[FEATURES]) for g in groups[1:]]
    y,vy,ay,ty=[g.y.to_numpy() for g in groups]
    candidates=[]
    for depth in [2,4,6]:
        for trees in [100,250]:
            m=model(max_depth=depth,n_estimators=trees).fit(x,y); candidates.append((log_loss(vy,m.predict_proba(v)[:,1]),depth,trees,m))
    pd.DataFrame([r[:3] for r in candidates],columns=['validation_logloss','depth','trees']).to_csv(out/'tuning.csv',index=False)
    _,depth,trees,m=min(candidates,key=lambda r:r[0]); config=dict(max_depth=depth,n_estimators=trees)
    lr=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=500)).fit(x,y)
    forest=rf().fit(x,y)
    p=lambda m,z:m.predict_proba(z)[:,1]
    rows=[]
    for name,z,yy in [('validation_2013',v,vy),('adaptation_2014',a,ay),('test_2015',t,ty)]:
        for label,fit in [('XGBoost',m),('Logistic',lr),('Random Forest',forest)]: rows.append(dict(cohort=name,method=label,**metrics(yy,p(fit,z))))
    pd.DataFrame(rows).to_csv(out/'temporal_metrics.csv',index=False)
    pd.DataFrame([dict(feature=c,year=g.year.iloc[0],psi=psi(tr[c],g[c])) for c in NUM+['loan_to_income','credit_age_months'] for g in [va,ad,te]]).to_csv(out/'psi.csv',index=False)
    pred=p(m,t); weighted=model(**config).fit(x,y,sample_weight=domain_weights(x,a)); rows=[]; curves={'Frozen':pred,'Weighted':p(weighted,t)}
    rng=np.random.default_rng(SEED); order=rng.permutation(len(a))
    for n in [500,2000,10000]:
        ix=order[:min(n,len(a))]; new=model(**config).fit(a[ix],ay[ix]); cal=recalibrate(p(m,a[ix]),ay[ix],pred)
        for label,pp in [('Frozen',pred),('Weighted',p(weighted,t)),('Recalibrated',cal),('Retrained',p(new,t))]: rows.append(dict(n=len(ix),method=label,**metrics(ty,pp)))
        curves.update({'Recalibrated':cal,'Retrained':p(new,t)})
    pd.DataFrame(rows).to_csv(out/'adaptation.csv',index=False)
    fig,ax=plt.subplots(); ax.plot([0,1],[0,1],'--',label='Ideal')
    for name,pp in curves.items(): obs,pr=calibration_curve(ty,pp,n_bins=10,strategy='quantile'); ax.plot(pr,obs,'o-',label=name)
    ax.set(xlabel='Predicted probability',ylabel='Observed charge-off fraction'); ax.legend(); fig.tight_layout(); fig.savefig(out/'calibration.png',dpi=180); plt.close(fig)

def generate(rng,n,kind='none',level=0):
    x=rng.normal(size=(n,10)); x[:,0]+=level if kind=='covariate' else 0
    f=-2+.8*x[:,0]-.6*x[:,1]+.7*x[:,2]+.4*x[:,0]*x[:,1]+.5*x[:,3]**2
    if kind=='concept': f+=level*(-1.6*x[:,0]+.8*x[:,4]+.5)
    return x,rng.binomial(1,expit(f))

def target(rng,n,kind,level):
    if kind!='label': return generate(rng,n,kind,level)
    x,y=generate(rng,n*8); k=int(n*level); ix=np.r_[rng.choice(np.flatnonzero(y==1),k,replace=False),rng.choice(np.flatnonzero(y==0),n-k,replace=False)]; rng.shuffle(ix); return x[ix],y[ix]

def simulation(out,reps):
    rows=[]
    for r in range(reps):
        rng=np.random.default_rng(SEED+r); x,y=generate(rng,10000); m=model(seed=SEED+r,n_estimators=120).fit(x,y)
        lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)).fit(x,y); forest=rf(SEED+r).fit(x,y)
        for kind,levels in [('none',[0]),('covariate',[.25,.5,1]),('label',[.25,.35,.45]),('concept',[.25,.5,1])]:
            for level in levels:
                a,ay=target(rng,2000,kind,level); t,ty=target(rng,5000,kind,level); pred=m.predict_proba(t)[:,1]
                w=np.exp(level*x[:,0]-level**2/2) if kind=='covariate' else domain_weights(x,a)
                w=np.clip(w,.1,10); w/=w.mean()
                weighted=model(seed=SEED+r,n_estimators=120).fit(x,y,sample_weight=w)
                new=model(seed=SEED+r,n_estimators=120).fit(a,ay)
                for name,pp in [('Logistic',lr.predict_proba(t)[:,1]),('Random Forest',forest.predict_proba(t)[:,1]),('Frozen',pred),('Weighted',weighted.predict_proba(t)[:,1]),('Recalibrated',recalibrate(m.predict_proba(a)[:,1],ay,pred)),('Retrained',new.predict_proba(t)[:,1])]: rows.append(dict(rep=r,shift=kind,level=level,method=name,psi_x1=psi(x[:,0],t[:,0]),**metrics(ty,pp)))
    df=pd.DataFrame(rows); df.to_csv(out/'simulation_raw.csv',index=False)
    df.groupby(['shift','level','method'])[['auc','ks','brier','logloss','psi_x1']].agg(['mean','std','count']).to_csv(out/'simulation_summary.csv')
    for metric in ['auc','brier']:
        for kind in ['covariate','label','concept']:
            fig,ax=plt.subplots(); sub=df[df['shift']==kind]
            for name,g in sub.groupby('method'):
                s=g.groupby('level')[metric].agg(['mean','sem']); ax.errorbar(s.index,s['mean'],yerr=1.96*s['sem'].fillna(0),marker='o',label=name)
            ax.set(xlabel='Shift parameter',ylabel=metric.upper(),title=kind); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{kind}_{metric}.png',dpi=180); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('accepted_2007_to_2018Q4.csv.gz')); ap.add_argument('--out',type=Path,default=Path('p9120_results')); ap.add_argument('--reps',type=int,default=30); ap.add_argument('--skip-real',action='store_true'); ap.add_argument('--skip-simulation',action='store_true'); args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if not args.skip_real: real(args.data,args.out)
    if not args.skip_simulation: simulation(args.out,args.reps)
if __name__=='__main__': main()
