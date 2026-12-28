"""Standalone V2; retrospective origination-cohort analysis. No RL.
Run with --quick for a smoke test, then without it for final analysis.
Original simulation is retained in V1, not rerun here.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import logit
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
A=['loan_amnt','annual_inc','dti','fico_range_low','delinq_2yrs','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc','home_ownership','purpose','emp_length','loan_to_income','credit_age_months']
# Older cohorts lack many newer bureau fields. B uses only fields passing a
# prespecified coverage screen in training and validation, never test.
EXTRA=['mths_since_last_delinq','mths_since_last_record','acc_now_delinq','collections_12_mths_ex_med','pub_rec_bankruptcies','tot_cur_bal','total_rev_hi_lim','acc_open_past_24mths','bc_open_to_buy','bc_util','mort_acc','num_accts_ever_120_pd','num_tl_90g_dpd_24m','num_tl_op_past_12m','pct_tl_nvr_dlq','percent_bc_gt_75','tot_hi_cred_lim','total_bc_limit','total_bal_ex_mort','verification_status','addr_state']
PRICE=['grade','int_rate','installment']
CAT=['home_ownership','purpose','emp_length','verification_status','addr_state','grade']
DERIVED=['loan_to_income','credit_age_months']
META=['issue_d','loan_status','term','application_type','earliest_cr_line']
def log(s): print(s,flush=True)
def load(path,out):
    cols=list(dict.fromkeys([c for c in A+EXTRA+PRICE if c not in DERIVED]+META))
    parts=[]; audits=[]
    for i,d in enumerate(pd.read_csv(path,usecols=cols,chunksize=100000,low_memory=False)):
        date=pd.to_datetime(d.issue_d,format='%b-%Y',errors='coerce'); d['year']=date.dt.year; d['month']=date.dt.year*12+date.dt.month
        d=d[d.term.astype(str).str.strip().eq('36 months') & d.application_type.eq('Individual') & d.year.between(2007,2015)].copy()
        audits.append(d.groupby(['year','loan_status']).size())
        d=d[d.loan_status.isin(['Fully Paid','Charged Off'])].copy()
        for c in cols:
            if c not in CAT+META: d[c]=pd.to_numeric(d[c].astype(str).str.rstrip('%'),errors='coerce').replace([np.inf,-np.inf],np.nan)
        for c in CAT: d[c]=d[c].fillna('Missing').astype(str)
        d['loan_to_income']=d.loan_amnt/d.annual_inc.where(d.annual_inc>0)
        e=pd.to_datetime(d.earliest_cr_line,format='%b-%Y',errors='coerce'); d['credit_age_months']=d.month-(e.dt.year*12+e.dt.month); d.loc[d.credit_age_months<0,'credit_age_months']=np.nan
        d['y']=d.loan_status.eq('Charged Off').astype(int)
        parts.append(d[['year','month','y']+A+EXTRA+PRICE]); log(f'Read chunk {i+1}')
    pd.concat(audits).groupby(level=[0,1]).sum().unstack(fill_value=0).to_csv(out/'cohort_status.csv')
    return pd.concat(parts,ignore_index=True)
def pred(m,x): return m.predict_proba(x)[:,1]
def metrics(y,p):
    f,t,_=roc_curve(y,p); return dict(auc=roc_auc_score(y,p),ks=max(t-f),ap=average_precision_score(y,p),brier=brier_score_loss(y,p),logloss=log_loss(y,p),observed=y.mean(),predicted=p.mean())
def lr(c=1):
    # scikit-learn 1.10+ alpha replaces C; older releases use C.
    import inspect
    kw={'alpha':1/c} if 'alpha' in inspect.signature(LogisticRegression).parameters else {'C':c}
    return LogisticRegression(max_iter=1000,**kw)
def make(name,cfg,seed,jobs):
    if name=='LR': return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),lr(**cfg))
    if name=='RF': return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),RandomForestClassifier(n_estimators=150,n_jobs=jobs,random_state=seed,max_features='sqrt',**cfg))
    return XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=jobs,random_state=seed,subsample=.85,colsample_bytree=.85,reg_lambda=5,**cfg)
def grid(name):
    if name=='LR': return [dict(c=c) for c in [.001,.01,.1,1,10,100]]
    if name=='RF': return [dict(max_depth=d,min_samples_leaf=l) for d in [8,12,18] for l in [10,40]]
    return [dict(max_depth=d,n_estimators=n,learning_rate=.05) for d in [2,4,6] for n in [150,300]]
def domain_weights(x,a):
    rng=np.random.default_rng(SEED); n=min(len(x),len(a),30000)
    m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),lr())
    m.fit(np.vstack([x[rng.choice(len(x),n,False)],a[rng.choice(len(a),n,False)]]),np.r_[np.zeros(n),np.ones(n)])
    p=np.clip(pred(m,x),.01,.99); w=np.clip(p/(1-p),.1,10); return w/w.mean()
def recalibrate(p,y,q):
    z=lambda a:logit(np.clip(a,1e-6,1-1e-6)).reshape(-1,1)
    return pred(lr(1e4).fit(z(p),y),z(q))
def run(d,out,args):
    groups=[d[d.year<=2012],d[d.year==2013],d[d.year==2014],d[d.year==2015]]
    if min(map(len,groups))==0: raise ValueError('Empty cohort')
    d.groupby('year').y.agg(['size','mean']).to_csv(out/'cohort_summary.csv')
    tr,va,ad,te=groups
    cov=pd.DataFrame({str(k):g[EXTRA].notna().mean() for k,g in zip([2012,2013,2014,2015],groups)})
    # Categorical missing values were encoded explicitly; exclude constant fields.
    for c in set(EXTRA)&set(CAT):
        for k,g in zip([2012,2013,2014,2015],groups): cov.loc[c,str(k)]=g[c].ne('Missing').mean()
    keep=[c for c in EXTRA if min(cov.loc[c,['2012','2013']])>=.5 and tr[c].nunique()>1]
    cov['included_B']=cov.index.isin(keep); cov.to_csv(out/'feature_coverage.csv')
    sets={'A':A,'B':A+keep,'C':A+keep+PRICE}; (out/'feature_sets.json').write_text(json.dumps(sets,indent=2))
    rows=[]; tuning=[]; saved={}; preds={}; ys=[g.y.to_numpy() for g in groups]; y,vy,ay,ty=ys
    for key,cols in sets.items():
        cat=[c for c in cols if c in CAT]; num=[c for c in cols if c not in CAT]
        prep=ColumnTransformer([('num','passthrough',num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
        x=prep.fit_transform(tr[cols]).astype('float32'); v,a,t=[prep.transform(g[cols]).astype('float32') for g in groups[1:]]
        for name in ['LR','RF','XGB']:
            best=None
            for cfg in grid(name)[:1] if args.quick else grid(name):
                m=make(name,cfg,SEED,args.jobs).fit(x,y); loss=log_loss(vy,pred(m,v)); tuning.append(dict(features=key,model=name,config=json.dumps(cfg),validation_logloss=loss))
                if best is None or loss<best[0]: best=(loss,cfg,m)
            _,cfg,m=best; log(f'{key} {name} selected {cfg}')
            for cohort,z,yy in [('validation',v,vy),('adaptation',a,ay),('test',t,ty)]: rows.append(dict(features=key,model=name,cohort=cohort,**metrics(yy,pred(m,z))))
            preds[(key,name)]=pred(m,t)
            if key=='B' and name=='XGB': saved=dict(x=x,v=v,a=a,t=t,m=m,cfg=cfg)
        pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False); pd.DataFrame(rows).to_csv(out/'feature_model_metrics.csv',index=False)
    # Primary adaptation feature set B fixed in advance, C sensitivity only.
    x,v,a,t,m,cfg=[saved[k] for k in ['x','v','a','t','m','cfg']]; frozen=pred(m,t)
    w=domain_weights(x,a); weighted=make('XGB',cfg,SEED,args.jobs).fit(x,y,sample_weight=w)
    fixed={'Frozen':frozen,'Importance weighted':pred(weighted,t)}
    pd.DataFrame({'weight':w}).describe().to_csv(out/'domain_weight_summary.csv')
    rows=[]; curves={}; reps=1 if args.quick else args.adapt_reps; budgets=[500,2000,10000] if not args.quick else [100]
    for r in range(reps):
        rng=np.random.default_rng(SEED+r); order=rng.permutation(len(a))
        for n in budgets:
            ix=order[:min(n,len(a))]; ax,al=a[ix],ay[ix]; xx=np.vstack([x,v,ax]); yy=np.r_[y,vy,al]
            # Include 2013 labels in pooled updates; also report a history-only
            # refresh to isolate the benefit of 2014 labels.
            months=np.r_[tr.month.to_numpy(),va.month.to_numpy(),ad.month.to_numpy()[ix]]
            weights=np.exp(-np.log(2)*(2014*12+12-months)/24); weights/=weights.mean()
            fits={}
            for label,z,zz,kw in [('Target only',ax,al,{}),('Pooled',xx,yy,{}),('Recency weighted',xx,yy,{'sample_weight':weights}),('Rolling 24 months',xx[months>=2013*12+1],yy[months>=2013*12+1],{})]:
                fits[label]=pred(make('XGB',cfg,SEED+r,args.jobs).fit(z,zz,**kw),t)
            more=dict(cfg,n_estimators=50,learning_rate=.03)
            fits['Continued boosting']=pred(make('XGB',more,SEED+r,args.jobs).fit(ax,al,xgb_model=m.get_booster()),t)
            fits['Recalibrated']=recalibrate(pred(m,ax),al,frozen)
            if r==0 and n==budgets[0]: history=pred(make('XGB',cfg,SEED,args.jobs).fit(np.vstack([x,v]),np.r_[y,vy]),t)
            allp={**fixed,'History refresh (through 2013)':history,**fits}
            for label,p in allp.items(): rows.append(dict(rep=r,n=len(ix),method=label,**metrics(ty,p)))
            if r==0 and n==budgets[-1]: curves=allp
            log(f'Adaptation replicate {r+1}/{reps}, n={n}'); pd.DataFrame(rows).to_csv(out/'adaptation_raw.csv',index=False)
    raw=pd.DataFrame(rows); raw.groupby(['n','method'])[['auc','ks','brier','logloss']].agg(['mean','std','count']).to_csv(out/'adaptation_summary.csv')
    # Paired test-row bootstrap: conditional on fitted models; first adaptation
    # replicate at largest budget only, not uncertainty across training samples.
    comparisons={**{f'{k}-{n}':p for (k,n),p in preds.items()},**curves}; rng=np.random.default_rng(SEED); bs=[]
    for b in range(5 if args.quick else args.bootstrap):
        ix=rng.integers(0,len(ty),len(ty)); yy=ty[ix]; ref=frozen[ix]; auc=roc_auc_score(yy,ref); br=brier_score_loss(yy,ref)
        for label,p in comparisons.items(): bs.append(dict(rep=b,method=label,delta_auc=roc_auc_score(yy,p[ix])-auc,delta_brier=brier_score_loss(yy,p[ix])-br))
    pd.DataFrame(bs).to_csv(out/'paired_bootstrap_raw.csv',index=False)
    pd.DataFrame(bs).groupby('method')[['delta_auc','delta_brier']].quantile([.025,.5,.975]).to_csv(out/'paired_bootstrap_ci.csv')
    for metric in ['auc','brier']:
        fig,ax=plt.subplots(figsize=(9,5))
        for label,g in raw.groupby('method'):
            s=g.groupby('n')[metric].agg(['mean','std']); ax.errorbar(s.index,s['mean'],yerr=s['std'].fillna(0),marker='o',label=label)
        ax.set(xscale='log',xlabel='New labeled loans',ylabel=metric.upper(),title='2015 retrospective test: adaptation (mean ± SD)'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/f'adaptation_{metric}.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(); hi=.05
    for label,p in curves.items():
        obs,pr=calibration_curve(ty,p,n_bins=10,strategy='quantile'); ax.plot(pr,obs,'o-',label=label); hi=max(hi,max(obs),max(pr))
    hi=min(1,hi*1.1); ax.plot([0,hi],[0,hi],'k--',label='Ideal'); ax.set(xlim=(0,hi),ylim=(0,hi),xlabel='Predicted probability',ylabel='Observed charge-off fraction'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/'calibration.png',dpi=180); plt.close(fig)
    log('V2 completed')
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('accepted_2007_to_2018Q4.csv.gz')); p.add_argument('--out',type=Path,default=Path('p9120_v2_results')); p.add_argument('--jobs',type=int,default=4); p.add_argument('--adapt-reps',type=int,default=5); p.add_argument('--bootstrap',type=int,default=200); p.add_argument('--quick',action='store_true'); args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    d=load(args.data,args.out)
    if args.quick: d=pd.concat([g.sample(min(1500,len(g)),random_state=SEED) for _,g in d.groupby('year')],ignore_index=True)
    run(d,args.out,args)
if __name__=='__main__': main()
