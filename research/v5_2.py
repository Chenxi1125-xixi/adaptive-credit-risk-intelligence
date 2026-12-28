"""Frozen DQN transfer to LendingClub historical replay; not live policy evaluation."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CAT=['home_ownership','purpose','emp_length']
NUM=['loan_amnt','annual_inc','dti','fico_range_low','delinq_2yrs','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc']
F=NUM+CAT
COSTS=[0,.001,.005,.01,.02]
class QNetwork(nn.Module):
    def __init__(self):
        super().__init__(); self.network=nn.Sequential(nn.Linear(10,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,3))
    def forward(self,x): return self.network(x)

def load(path,quick):
    parts=[]
    for d in pd.read_csv(path,usecols=F+['issue_d','loan_status','term','application_type'],chunksize=100000):
        t=pd.to_datetime(d.issue_d,format='%b-%Y',errors='coerce'); d['month']=t.dt.year*12+t.dt.month-1
        d=d.loc[d.term.str.strip().eq('36 months') & d.application_type.eq('Individual') & d.loan_status.isin(['Fully Paid','Charged Off']) & t.dt.year.between(2007,2015)].copy()
        d['y']=d.loan_status.eq('Charged Off').astype(int)
        for c in NUM: d[c]=pd.to_numeric(d[c].astype(str).str.rstrip('%'),errors='coerce')
        for c in CAT: d[c]=d[c].fillna('Missing').astype(str)
        if quick: d=d.sample(frac=.05,random_state=9120)
        parts.append(d[F+['month','y']])
    return pd.concat(parts,ignore_index=True)

def divergence(a,b):
    a=np.asarray(a); b=np.asarray(b)
    if not len(a) or not len(b): return 0.,0.
    e=np.unique(np.quantile(a,np.linspace(0,1,11)))
    if len(e)==1: edges=np.array([-np.inf,e[0],np.nextafter(e[0],np.inf),np.inf])
    else: edges=np.r_[-np.inf,e[1:-1],np.inf]
    p=np.histogram(a,edges)[0]+.5; q=np.histogram(b,edges)[0]+.5; p=p/p.sum(); q=q/q.sum(); m=(p+q)/2
    return float(np.sum((q-p)*np.log(q/p))),float(.5*np.sum(p*np.log(p/m)+q*np.log(q/m)))

def fit(d,now,lag,kind,recency,jobs):
    train=d[d.month+lag<now]; assert train.month.max()+lag<now
    if train.y.nunique()!=2: raise ValueError('Insufficient mature labels')
    prep=ColumnTransformer([('num',SimpleImputer(strategy='median',add_indicator=True),NUM),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)],sparse_threshold=0)
    x=prep.fit_transform(train[F]); w=np.exp(-np.log(2)*(now-lag-1-train.month)/24) if recency else np.ones(len(train)); w=w/w.mean()
    model=(XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.05,tree_method='hist',n_jobs=jobs,random_state=9120) if kind=='XGB' else LGBMClassifier(n_estimators=150,max_depth=3,num_leaves=8,learning_rate=.05,n_jobs=jobs,random_state=9120,verbosity=-1))
    model.fit(x,train.y,sample_weight=w)
    # Reference is the latest eligible quarter, not the entire expanding history.
    ref=train[train.month>=train.month.max()-2]; return prep,model,ref

def predict(obj,d): return obj[1].predict_proba(obj[0].transform(d[F]))[:,1]
def metrics(d,p):
    y=d.y.to_numpy(); f,t,_=roc_curve(y,p); ix=np.argsort(p,kind='stable')[:max(1,int(.7*len(p)))]; exposure=d.loan_amnt.to_numpy()[ix]
    return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),ks=float(max(t-f)),brier=brier_score_loss(y,p),credit_loss=float(np.sum(exposure*y[ix]*.6)/exposure.sum()),n=len(y))

def run(d,kind,lag,agents,costs,jobs):
    start=2013*12; dates=list(range(start,2016*12,3)); cache={}; pred={}; met={}; drift={}; rows=[]
    cohorts={q:d[d.month.between(q,q+2)] for q in [start-3]+dates}
    for q in dates:
        for rec in [0,1]:
            if q==start and rec: continue
            key=(q,rec); obj=fit(d,q,lag,kind,rec,jobs); cache[key]=obj
            ref=obj[2]; rp=predict(obj,ref)
            for t in dates:
                if t<q: continue
                test=cohorts[t]; p=predict(obj,test); pred[key,t]=p; met[key,t]=metrics(test,p)
                prev=cohorts[t-3]; pp=predict(obj,prev); sp,js=divergence(rp,pp)
                fs=[divergence(ref[c].fillna(-999),prev[c].fillna(-999))[0] for c in NUM]
                drift[key,t]=(sp,float(np.mean(fs)),max(fs),js)
        print(kind,lag,q,flush=True)
    for cost in costs:
        for policy in ['Frozen','Annual','Quarterly','Recency Quarterly','PSI 0.20','PSI 0.25']+list(agents):
            key=(start,0); prev_action=0; history=[]; cumulative=0.
            for i,q in enumerate(dates):
                sp,meanp,maxp,js=drift[key,q]; mature=[r for r in history if r['month']+2+lag<q]; da=mature[-1]['auc'] if mature else .63; db=mature[-1]['brier'] if mature else .115
                # V5.1 state order: time elapsed is NOT new label count. Real PSI is a proxy for latent mismatch.
                raw=np.array([sp,meanp,maxp,js,da,db,min((q-key[0])/36,2),min(i/12,2),prev_action/2,cost/.02],dtype=np.float32)
                state=raw.copy(); state[:4]=np.clip(state[:4],0,1); state[1]=min(state[1],.30); state[2]=min(state[2],.60); state[3]=min(state[3],.15)
                if i==0: action=0
                elif policy=='Frozen': action=0
                elif policy=='Annual': action=int(i%4==0)
                elif policy=='Quarterly': action=1
                elif policy=='Recency Quarterly': action=2
                elif policy.startswith('PSI'): action=int(sp>=float(policy.split()[1]))
                else:
                    with torch.no_grad(): action=int(agents[policy](torch.from_numpy(state)).argmax().item())
                if action: key=(q,action-1)
                m=met[key,q]; total=m['credit_loss']+cost*int(action!=0); cumulative-=total
                row=dict(model=kind,lag=lag,update_cost=cost,policy=policy,month=q,quarter=f'{q//12}Q{q%12//3+1}',action=action,updated=int(action!=0),fit_month=key[0],recency=key[1],score_psi=sp,mean_feature_psi=meanp,max_feature_psi=maxp,js=js,delayed_auc=da,delayed_brier=db,state_clipped=int(np.any(raw!=state)),**m,total_cost=total,reward=-total,cumulative_reward=cumulative)
                rows.append(row); history.append(row); prev_action=action
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--weights',nargs='+',required=True); p.add_argument('--out',default='v5_2_results'); p.add_argument('--jobs',type=int,default=4); p.add_argument('--quick',action='store_true'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1)
    agents={}
    for path in a.weights:
        m=QNetwork(); m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); m.eval(); agents['DQN '+Path(path).stem]=m
    d=load(a.data,a.quick); d.groupby('month').y.agg(['size','mean']).to_csv(out/'cohort_audit.csv'); rows=[]
    for kind in (['XGB'] if a.quick else ['XGB','LGBM']):
        for lag in ([36] if a.quick else [36,42,48]):
            rows.extend(run(d,kind,lag,agents,[.005] if a.quick else COSTS,a.jobs)); pd.DataFrame(rows).to_csv(out/'quarterly_metrics.csv',index=False)
    r=pd.DataFrame(rows); keys=['model','lag','update_cost','policy']; s=r.groupby(keys).agg(auc=('auc','mean'),ks=('ks','mean'),brier=('brier','mean'),credit_loss=('credit_loss','mean'),total_cost=('total_cost','mean'),updates=('updated','sum'),reward=('reward','sum'),clipped_fraction=('state_clipped','mean')).reset_index(); s.to_csv(out/'policy_summary.csv',index=False)
    ref=s[s.policy=='PSI 0.20'].drop(columns='policy'); pair=s.merge(ref,on=keys[:-1],suffixes=('','_psi')); pair['cost_delta']=pair.total_cost-pair.total_cost_psi; pair.to_csv(out/'paired_vs_psi.csv',index=False)
    subset=r[(r.model=='XGB')&(r.lag==36)&(r.update_cost==.005)]
    for metric in ['auc','cumulative_reward','total_cost']:
        fig,ax=plt.subplots(figsize=(10,5));
        for name,g in subset.groupby('policy'): ax.plot(g.quarter,g[metric],marker='.',label=name)
        ax.set_ylabel(metric); ax.tick_params(axis='x',rotation=45); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=150); plt.close(fig)
    (out/'assumptions.json').write_text(json.dumps(dict(quick=a.quick,approval=.7,lgd=.6,initial_fit_charged=False,lag='assumed embargo, not observed label availability',state='proxy transfer with clipping',cohort='terminal accepted loans only',period='2013-2015 previously examined',cost='hypothetical per-quarter rate penalty'),indent=2)); print(s.to_string(index=False))
if __name__=='__main__': main()
