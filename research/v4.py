"""V4: retrospective quarterly credit-risk monitoring. Python 3.10+.
All triggers use prior-quarter features or embargoed outcomes. Terminal labels
are a proxy, not verified point-in-time outcomes. No production lending claims.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED=9120
FEATURES=['loan_amnt','annual_inc','dti','fico_range_low','delinq_2yrs','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc','home_ownership','purpose','emp_length']
CAT=['home_ownership','purpose','emp_length']
NUM=[c for c in FEATURES if c not in CAT]
THRESHOLDS=[.05,.10,.15,.20,.25]
POLICIES=['frozen','annual','quarterly','recency_quarterly']+[f'psi_{t:.2f}' for t in THRESHOLDS]+['feature','performance','hybrid']

def load(path):
    parts=[]
    for d in pd.read_csv(path,usecols=FEATURES+['issue_d','loan_status','term','application_type'],chunksize=100000,low_memory=False):
        t=pd.to_datetime(d.issue_d,format='%b-%Y',errors='coerce')
        d['month']=t.dt.year*12+t.dt.month-1
        d=d.loc[d.term.astype(str).str.strip().eq('36 months') & d.application_type.eq('Individual') & d.loan_status.isin(['Fully Paid','Charged Off']) & t.dt.year.between(2007,2015)].copy()
        d['y']=d.loan_status.eq('Charged Off').astype(int)
        for c in NUM: d[c]=pd.to_numeric(d[c].astype(str).str.rstrip('%'),errors='coerce').replace([np.inf,-np.inf],np.nan)
        for c in CAT: d[c]=d[c].fillna('Missing').astype(str)
        parts.append(d[FEATURES+['month','y']])
    return pd.concat(parts,ignore_index=True)

def distribution(a,b,categorical=False):
    if categorical:
        levels=pd.Index(a).union(pd.Index(b)).unique()
        p=pd.Series(a).value_counts().reindex(levels,fill_value=0).to_numpy()
        q=pd.Series(b).value_counts().reindex(levels,fill_value=0).to_numpy()
    else:
        a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
        valid=a[np.isfinite(a)]
        cuts=np.unique(np.quantile(valid,np.linspace(0,1,11)[1:-1])) if len(valid) else []
        edges=np.r_[-np.inf,cuts,np.inf]
        p=np.r_[np.histogram(a[np.isfinite(a)],edges)[0],(~np.isfinite(a)).sum()]
        q=np.r_[np.histogram(b[np.isfinite(b)],edges)[0],(~np.isfinite(b)).sum()]
    p=p/p.sum(); q=q/q.sum(); p=np.maximum(p,1e-6); q=np.maximum(q,1e-6); p/=p.sum(); q/=q.sum()
    return float(np.sum((q-p)*np.log(q/p))),float(jensenshannon(p,q,base=2)**2)

def fit(train,now,kind,weighted,args):
    assert train.month.max()<now-args.delay
    prep=ColumnTransformer([('num',SimpleImputer(strategy='median',add_indicator=True),NUM),('cat',OneHotEncoder(handle_unknown='ignore'),CAT)])
    common=dict(n_estimators=30 if args.quick else 150,learning_rate=.05,n_jobs=args.jobs,random_state=SEED,max_depth=3)
    model=XGBClassifier(**common,tree_method='hist',eval_metric='logloss') if kind=='XGB' else LGBMClassifier(**common,num_leaves=8,verbosity=-1)
    pipe=Pipeline([('prep',prep),('model',model)])
    w=np.exp(-np.log(2)*(now-args.delay-train.month.to_numpy())/24) if weighted else np.ones(len(train))
    pipe.fit(train[FEATURES],train.y,model__sample_weight=w/w.mean())
    return pipe

def predict(m,d): return m.predict_proba(d[FEATURES])[:,1]

def evaluate(d,p,approval=.7,lgd=.6):
    y=d.y.to_numpy(); f,t,_=roc_curve(y,p)
    ix=np.argsort(p,kind='stable')[:max(1,int(approval*len(p)))]; e=d.loan_amnt.to_numpy()[ix]
    return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),ks=float(max(t-f)),brier=brier_score_loss(y,p),loss=float(np.sum(e*y[ix]*lgd)/e.sum()),approved_default=float(y[ix].mean()),approval=float(len(ix)/len(y)))

def quarter(m): return f'{m//12}Q{m%12//3+1}'

def run(d,out,args):
    rows=[]; features=[]; scenarios=[]; explain=[]
    for kind in ['XGB','LGBM']:
        states={}; cache={}; initial=2013*12
        for now in range(initial,2016*12,3):
            # Strict month boundary: all loans in a month have aged >= delay.
            eligible=d[d.month<now-args.delay]; monitor=eligible[eligible.month>=now-args.delay-6]
            train=eligible[eligible.month<now-args.delay-6]
            prior=d[d.month.between(now-3,now-1)]; test=d[d.month.between(now,now+2)]
            if any(x.y.nunique()<2 for x in [train,monitor,test]) or prior.empty: raise ValueError(f'Insufficient data at {quarter(now)}')
            for policy in POLICIES:
                state=states.get(policy); first=state is None; update=first; reason='initial' if first else 'keep'; sp=sj=fp=fj=drop=rise=np.nan
                if not first:
                    m,ref,refp,last,base_auc,base_brier=state
                    sp,sj=distribution(refp,predict(m,prior))
                    vals=[]
                    for c in FEATURES:
                        a,b=distribution(ref[c],prior[c],c in CAT); vals.append((a,b)); features.append(dict(model=kind,policy=policy,quarter=quarter(now),feature=c,psi=a,js=b))
                    fp=max(v[0] for v in vals); fj=max(v[1] for v in vals)
                    # Only use holdout months never seen by the current model.
                    fresh=monitor[monitor.month>=last-args.delay-6]
                    if fresh.y.nunique()==2:
                        mp=predict(m,fresh); drop=base_auc-roc_auc_score(fresh.y,mp); rise=brier_score_loss(fresh.y,mp)-base_brier
                    perf=(drop>=.02 or rise>=.005); feat=(fp>=.25 or fj>=.10)
                    update=(policy=='annual' and now-last>=12) or policy in ['quarterly','recency_quarterly'] or (policy.startswith('psi_') and sp>=float(policy[4:])) or (policy=='feature' and feat) or (policy=='performance' and perf) or (policy=='hybrid' and (sp>=.10 or feat or perf))
                    if update: reason=policy
                if update:
                    key=(now,policy=='recency_quarterly')
                    if key not in cache:
                        m=fit(train,now,kind,key[1],args); ref=train[FEATURES].sample(min(10000,len(train)),random_state=SEED); refp=predict(m,ref); mp=predict(m,monitor)
                        cache[key]=(m,ref,refp,now,roc_auc_score(monitor.y,mp),brier_score_loss(monitor.y,mp))
                    states[policy]=cache[key]
                m,_,_,last,_,_=states[policy]; p=predict(m,test)
                rows.append(dict(model=kind,policy=policy,quarter=quarter(now),n=len(test),train_max_allowed=int(now-args.delay-7),last_fit=quarter(last),updated=int(update),reason=reason,score_psi=sp,score_js=sj,max_feature_psi=fp,max_feature_js=fj,auc_drop=drop,brier_rise=rise,**evaluate(test,p)))
                for ar in [.5,.7,.9]:
                    for lgd in [.4,.6,.8]:
                        scenarios.append(dict(model=kind,policy=policy,quarter=quarter(now),approval_target=ar,lgd=lgd,updated=int(update),loss=evaluate(test,p,ar,lgd)['loss']))
                if now==2015*12+9 and policy=='quarterly': explain.append((kind,m,test))
            print(kind,quarter(now),flush=True)
        cache.clear()
    r=pd.DataFrame(rows); r.to_csv(out/'quarterly_metrics.csv',index=False); pd.DataFrame(features).to_csv(out/'feature_drift.csv',index=False)
    s=r.groupby(['model','policy']).agg(auc=('auc','mean'),ap=('ap','mean'),ks=('ks','mean'),brier=('brier','mean'),loss=('loss','mean'),fits=('updated','sum'),quarters=('quarter','size')).reset_index(); s.to_csv(out/'policy_summary.csv',index=False)
    sc=pd.DataFrame(scenarios); sc.to_csv(out/'scenario_quarterly.csv',index=False)
    costs=[]
    for (kind,policy,ar,lgd),g in sc.groupby(['model','policy','approval_target','lgd']):
        for cost in [0,.001,.005,.01,.02]:
            costs.append(dict(model=kind,policy=policy,approval_target=ar,lgd=lgd,update_cost=cost,mean_loss=g.loss.mean(),fits=g.updated.sum(),objective=g.loss.mean()+cost*(g.updated.sum()-1)/len(g)))
    pd.DataFrame(costs).to_csv(out/'cost_sensitivity.csv',index=False)
    # Paired quarter differences: descriptive, not independent-quarter CIs.
    base=r[r.policy.eq('frozen')][['model','quarter','auc','loss']].rename(columns={'auc':'base_auc','loss':'base_loss'}); delta=r.merge(base,on=['model','quarter']); delta['delta_auc']=delta.auc-delta.base_auc; delta['delta_loss']=delta.loss-delta.base_loss; delta.to_csv(out/'paired_quarter_deltas.csv',index=False)
    for kind,g in r.groupby('model'):
        fig,ax=plt.subplots(figsize=(12,6))
        for name,h in g.groupby('policy'): ax.plot(h.quarter,h.auc,marker='.',label=name)
        ax.tick_params(axis='x',rotation=45); ax.set_ylabel('AUC'); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(out/f'{kind}_quarterly_auc.png',dpi=150); plt.close(fig)
    if not args.no_shap:
        import shap
        for kind,m,test in explain:
            prep=m.named_steps['prep']; x=prep.transform(test[FEATURES].sample(min(500,len(test)),random_state=SEED)); x=x.toarray() if hasattr(x,'toarray') else x
            v=shap.TreeExplainer(m.named_steps['model']).shap_values(x)
            if isinstance(v,list): v=v[-1]
            v=np.asarray(v); v=v[:,:,-1] if v.ndim==3 else v
            imp=pd.DataFrame({'feature':prep.get_feature_names_out(),'mean_abs_shap':np.abs(v).mean(axis=0)}).sort_values('mean_abs_shap',ascending=False); imp.to_csv(out/f'{kind}_shap.csv',index=False)
            fig,ax=plt.subplots(figsize=(8,6)); imp.head(15).iloc[::-1].plot.barh(x='feature',y='mean_abs_shap',ax=ax,legend=False); fig.tight_layout(); fig.savefig(out/f'{kind}_shap.png',dpi=150); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='accepted_2007_to_2018Q4.csv.gz'); p.add_argument('--out',default='v4_results'); p.add_argument('--jobs',type=int,default=4); p.add_argument('--delay',type=int,default=36); p.add_argument('--quick',action='store_true'); p.add_argument('--no-shap',action='store_true'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    d=load(a.data)
    if a.quick: d=d.groupby('month',group_keys=False).sample(frac=.05,random_state=SEED)
    d.groupby('month').y.agg(['size','mean']).to_csv(out/'cohort_audit.csv'); run(d,out,a)
if __name__=='__main__': main()
