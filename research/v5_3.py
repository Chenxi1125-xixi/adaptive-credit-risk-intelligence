"""V5.3: data-driven Double DQN maintenance, exploratory historical replay."""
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


# Development rewards must be mature before the frozen 2015 evaluation begins.
START=2011*12; TEST=2015*12; END=2016*12
SEEDS=[42,123,2026]
BASE=['Frozen','Annual','Quarterly','Recency Quarterly','PSI 0.20','PSI 0.25','Cost-adaptive PSI']

def bank(d,kind,lag,jobs):
    dates=list(range(START,END,3)); cohorts={q:d[d.month.between(q,q+2)] for q in [START-3]+dates}
    met={}; drift={}; counts={}; rates={}
    for q in dates:
        eligible=d[d.month+lag<q]; counts[q]=len(eligible); rates[q]=eligible.y.mean()
        if len(eligible)<100 or eligible.y.nunique()!=2: continue
        for rec in (0,1):
            obj=fit(d,q,lag,kind,rec,jobs); ref=obj[2]; rp=predict(obj,ref); key=(q,rec)
            for t in dates:
                if t<q: continue
                test=cohorts[t]; prev=cohorts[t-3]
                if test.y.nunique()!=2 or prev.empty: raise ValueError('Quarter too small; increase sample fraction')
                met[key,t]=metrics(test,predict(obj,test))
                sp,js=divergence(rp,predict(obj,prev)); fs=[divergence(ref[c].fillna(-999),prev[c].fillna(-999))[0] for c in NUM]
                drift[key,t]=(sp,float(np.mean(fs)),max(fs),js)
        print('bank',kind,lag,q,flush=True)
    dates=[q for q in dates if ((q,0),q) in met]
    return dates,met,drift,counts,rates

class Replay:
    def __init__(self,b,lag,cost,dates,feedback=True):
        self.b=b; self.lag=lag; self.cost=cost; self.dates=dates; self.feedback=feedback; self.i=0; self.key=(dates[0],0); self.history=[]; self.prev=0
    def state(self):
        q=self.dates[self.i]; _,met,drift,counts,rates=self.b
        sp,mp,xp,js=drift[self.key,q]; mature=[r for r in self.history if r['month']+2+self.lag<q]; m=mature[-1] if mature and self.feedback else None
        return np.array([sp,mp,xp,js,(q-self.key[0])/3,m['auc'] if m else 0,m['brier'] if m else 0,float(m is not None),rates[q],np.log1p(counts[q]),self.cost,self.lag/12,self.prev],np.float32)
    def step(self,a):
        q=self.dates[self.i]; _,met,_,_,_=self.b; a=int(a) if self.i else 0
        if a: self.key=(q,a-1)
        m=met[self.key,q]; total=m['credit_loss']+self.cost*bool(a); row=dict(month=q,quarter=f'{q//12}Q{q%12//3+1}',action=a,fit_month=self.key[0],updated=int(bool(a)),total_cost=total,reward=-total,**m)
        self.history.append(row); self.prev=a; self.i+=1; done=self.i==len(self.dates)
        return row,done

def rule(name,s):
    if name=='Frozen': return 0
    if name=='Annual': return int(s[4]>=4)
    if name=='Quarterly': return 1
    if name=='Recency Quarterly': return 2
    if name=='Cost-adaptive PSI': return int(s[0]>=.15+15*s[10])
    return int(s[0]>=float(name.split()[-1]))

def network(): return nn.Sequential(nn.Linear(13,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,3))

def train(b,lag,dev,episodes,feedback):
    from collections import deque
    # Generate scaling data exclusively from mature development trajectories.
    rng=np.random.default_rng(9120); samples=[]
    for _ in range(80):
        e=Replay(b,lag,float(rng.choice(COSTS)),dev,feedback)
        while e.i<len(dev):
            samples.append(e.state()); e.step(rng.integers(3))
    x=np.stack(samples); mu=x.mean(0); sd=x.std(0); sd=np.maximum(sd,np.array([.01,.01,.01,.005,1,.05,.03,1,.03,.3,.005,1,1])); lo=x.min(0); hi=x.max(0)
    def norm(s): return np.clip((s-mu)/sd,-8,8).astype(np.float32)
    agents=[]; logs=[]
    for seed in SEEDS:
        torch.manual_seed(seed); rng=np.random.default_rng(seed); net=network(); target=network(); target.load_state_dict(net.state_dict()); opt=torch.optim.Adam(net.parameters(),lr=.001); buf=deque(maxlen=20000); steps=0
        for ep in range(episodes):
            e=Replay(b,lag,float(rng.choice(COSTS)),dev,feedback); reward=0
            while e.i<len(dev):
                s=norm(e.state()); first=e.i==0
                with torch.no_grad(): a=int(net(torch.tensor(s)).argmax())
                if rng.random()<max(.05,1-ep/max(1,episodes*.8)): a=int(rng.integers(3))
                if first: a=0
                row,done=e.step(a); r=row['reward']; reward+=r; ns=np.zeros(13,np.float32) if done else norm(e.state())
                if not first: buf.append((s,a,r,ns,done))
                if len(buf)>=32:
                    batch=[buf[i] for i in rng.choice(len(buf),32,replace=False)]; ss,aa,rr,nnn,dd=zip(*batch)
                    ss=torch.tensor(np.stack(ss)); aa=torch.tensor(aa); rr=torch.tensor(rr,dtype=torch.float32); nnn=torch.tensor(np.stack(nnn)); dd=torch.tensor(dd,dtype=torch.float32)
                    with torch.no_grad(): y=rr+.95*(1-dd)*target(nnn).gather(1,net(nnn).argmax(1,keepdim=True)).squeeze(1)
                    loss=torch.nn.functional.smooth_l1_loss(net(ss).gather(1,aa[:,None]).squeeze(1),y); opt.zero_grad(); loss.backward(); opt.step(); steps+=1
                    if steps%50==0: target.load_state_dict(net.state_dict())
            logs.append(dict(seed=seed,episode=ep,reward=reward,feedback=feedback))
        agents.append(net.eval())
    return agents,(mu,sd,lo,hi),logs

def evaluate(b,lag,kind,dates,agents,scale,cost,feedback,ablation=False):
    mu,sd,lo,hi=scale; rows=[]
    policies=['Ensemble no feedback'] if ablation else BASE+[f'DQN {s}' for s in SEEDS]+['Ensemble DQN','Safe Ensemble DQN']
    for policy in policies:
        e=Replay(b,lag,cost,dates,feedback); cumulative=0
        while e.i<len(dates):
            q=dates[e.i]; s=e.state(); ood=bool(np.any((s<lo-2*sd)|(s>hi+2*sd))); fallback=False; disagree=False
            # Pre-test warm-up is a fixed annual policy for every strategy, with genuine archived predictions.
            if q<TEST: a=rule('Annual',s)
            elif policy in BASE: a=rule(policy,s)
            else:
                z=torch.tensor(np.clip((s-mu)/sd,-8,8).astype(np.float32))
                with torch.no_grad(): values=np.stack([net(z).numpy() for net in agents]); votes=values.argmax(1)
                disagree=len(set(votes))>1
                a=int(values[SEEDS.index(int(policy.split()[-1]))].argmax()) if policy.startswith('DQN ') else int(values.mean(0).argmax())
                if policy=='Safe Ensemble DQN' and (ood or disagree): a=rule('Cost-adaptive PSI',s); fallback=True
            row,_=e.step(a)
            if q>=TEST:
                cumulative+=row['reward']; rows.append(dict(model=kind,lag=lag,update_cost=cost,policy=policy,delayed_auc=s[5] if s[7] else np.nan,delayed_brier=s[6] if s[7] else np.nan,feedback_available=int(s[7]),score_psi=s[0],ood=int(ood),disagreement=int(disagree),fallback=int(fallback),cumulative_reward=cumulative,**row))
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',default='v5_3_results'); p.add_argument('--jobs',type=int,default=4); p.add_argument('--episodes',type=int,default=300); p.add_argument('--quick',action='store_true'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1)
    d=load(a.data,False)
    if a.quick: d=d.groupby('month',group_keys=False).sample(frac=.20,random_state=9120)
    d.groupby('month').y.agg(['size','mean']).to_csv(out/'cohort_audit.csv'); rows=[]; logs=[]; audit=[]
    for kind in (['XGB'] if a.quick else ['XGB','LGBM']):
        for lag in ([36] if a.quick else [36,42,48]):
            b=bank(d,kind,lag,a.jobs); dates=b[0]; dev=[q for q in dates if q+2+lag<TEST]; audit.append(dict(model=kind,lag=lag,development_quarters=len(dev),status='run' if len(dev)>=3 else 'insufficient mature development quarters'))
            if len(dev)<3: continue
            for feedback in (True,False):
                agents,scale,log=train(b,lag,dev,min(a.episodes,30) if a.quick else a.episodes,feedback); logs.extend(dict(model=kind,lag=lag,**r) for r in log)
                for seed,net in zip(SEEDS,agents): torch.save(net.state_dict(),out/f'{kind}_{lag}_{seed}_feedback{int(feedback)}.pt')
                np.savez(out/f'{kind}_{lag}_scale_feedback{int(feedback)}.npz',mu=scale[0],sd=scale[1],lo=scale[2],hi=scale[3])
                for cost in ([.005] if a.quick else COSTS): rows.extend(evaluate(b,lag,kind,dates,agents,scale,cost,feedback,not feedback))
            pd.DataFrame(rows).to_csv(out/'quarterly_metrics.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'development_audit.csv',index=False); pd.DataFrame(logs).to_csv(out/'training_rewards.csv',index=False)
    if not rows: raise RuntimeError('No eligible development window; see development_audit.csv')
    r=pd.DataFrame(rows); keys=['model','lag','update_cost','policy']; s=r.groupby(keys).agg(auc=('auc','mean'),ks=('ks','mean'),brier=('brier','mean'),credit_loss=('credit_loss','mean'),total_cost=('total_cost','mean'),updates=('updated','sum'),reward=('reward','sum'),fallback=('fallback','mean'),feedback=('feedback_available','mean')).reset_index(); s.to_csv(out/'policy_summary.csv',index=False)
    for baseline in ['Annual','PSI 0.20','Cost-adaptive PSI']:
        ref=s[s.policy==baseline].drop(columns='policy'); pair=s.merge(ref,on=keys[:-1],suffixes=('','_baseline')); pair['cost_delta']=pair.total_cost-pair.total_cost_baseline; pair.to_csv(out/f'paired_vs_{baseline.replace(" ","_")}.csv',index=False)
    for metric in ['auc','total_cost','cumulative_reward']:
        fig,ax=plt.subplots(figsize=(11,5)); sub=r[(r.model=='XGB')&(r.lag==36)&(r.update_cost==.005)]
        for name,g in sub.groupby('policy'): ax.plot(g.quarter,g[metric],marker='.',label=name)
        ax.set_ylabel(metric); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=150); plt.close(fig)
    (out/'assumptions.json').write_text(json.dumps(dict(quick=a.quick,approval=.7,lgd=.6,development='only quarters assumed mature before 2015Q1',evaluation='2015 previously examined; exploratory, not independent',warmup='annual common policy',lag='assumed embargo',cost='hypothetical',cohort='terminal accepted loans',feedback_limitation='development trajectories may have no mature own predictions; ablation may be identical',ood='heuristic, not a safety guarantee',episodes='repeated same historical trajectory, not independent markets'),indent=2)); print(s.to_string(index=False))
if __name__=='__main__': main()
