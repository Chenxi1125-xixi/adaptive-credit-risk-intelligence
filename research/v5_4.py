"""V5.4: monthly, cost-sensitive dueling Double DQN; exploratory historical replay."""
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
START=2010*12; TEST=2015*12; END=2016*12
STEP=1
SEEDS=[42,123,2026]
BASE=['Frozen','Annual','Quarterly','Recency Quarterly','PSI 0.20','PSI 0.25','Cost-adaptive PSI']

def bank(d,kind,lag,jobs):
    dates=list(range(START,END,STEP)); cohorts={q:d[d.month.between(q,q+STEP-1)] for q in [START-STEP]+dates}
    met={}; drift={}; counts={}; rates={}
    for q in dates:
        eligible=d[d.month+lag<q]; counts[q]=len(eligible); rates[q]=eligible.y.mean()
        if len(eligible)<100 or eligible.y.nunique()!=2: continue
        if cohorts[q].y.nunique()!=2 or cohorts[q-STEP].empty: continue
        for rec in (0,1):
            obj=fit(d,q,lag,kind,rec,jobs); ref=obj[2]; rp=predict(obj,ref); key=(q,rec)
            for t in dates:
                if t<q: continue
                test=cohorts[t]; prev=cohorts[t-STEP]
                if test.y.nunique()!=2 or prev.empty: continue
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
        sp,mp,xp,js=drift[self.key,q]; mature=[r for r in self.history if r['month']+STEP-1+self.lag<q]; m=mature[-1] if mature and self.feedback else None
        return np.array([sp,mp,xp,js,(q-self.key[0])/STEP,m['auc'] if m else 0,m['brier'] if m else 0,float(m is not None),rates[q],np.log1p(counts[q]),self.cost,self.lag/12,self.prev],np.float32)
    def step(self,a):
        q=self.dates[self.i]; _,met,_,_,_=self.b; a=int(a) if self.i else 0
        if a: self.key=(q,a-1)
        m=met[self.key,q]; total=m['credit_loss']+self.cost*bool(a)*3/STEP; row=dict(month=q,period=f'{q//12}-{q%12+1:02d}',action=a,fit_month=self.key[0],updated=int(bool(a)),total_cost=total,reward=-total,**m)
        self.history.append(row); self.prev=a; self.i+=1; done=self.i==len(self.dates)
        return row,done

def rule(name,s):
    if name=='Frozen': return 0
    if name=='Annual': return int(s[4]>=12/STEP)
    if name=='Quarterly': return int(s[4]>=3/STEP)
    if name=='Recency Quarterly': return 2 if s[4]>=3/STEP else 0
    if name=='Cost-adaptive PSI': return int(s[0]>=.15+15*s[10])
    return int(s[0]>=float(name.split()[-1]))

class Dueling(nn.Module):
    def __init__(self):
        super().__init__(); self.body=nn.Sequential(nn.Linear(13,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU()); self.v=nn.Linear(64,1); self.a=nn.Linear(64,3)
    def forward(self,x):
        h=self.body(x); a=self.a(h); return self.v(h)+a-a.mean(dim=-1,keepdim=True)
def network(): return Dueling()


def states(b,lag,dates,seed=9120):
    rng=np.random.default_rng(seed); x=[]; gains=[]
    for _ in range(60):
        e=Replay(b,lag,float(rng.choice(COSTS)),dates)
        while e.i<len(dates):
            s=e.state(); q=dates[e.i]
            if e.i:
                x.append(s); base=b[1][e.key,q]['credit_loss']; gains.append([base-b[1][(q,a),q]['credit_loss'] for a in (0,1)])
            e.step(rng.integers(3))
    return np.stack(x),np.array(gains)

def train54(b,lag,dev,episodes):
    from collections import deque
    from sklearn.linear_model import Ridge
    x,g=states(b,lag,dev); mu=np.median(x,axis=0); sd=np.maximum((np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0))/1.349,[.02,.02,.02,.01,1,.05,.03,1,.03,.3,.005,1,1]);
    def norm(s): return np.clip((s-mu)/sd,-8,8).astype(np.float32)
    ridge=Ridge(alpha=10).fit(norm(x),g); agents=[]; logs=[]
    for seed in SEEDS:
        torch.manual_seed(seed); rng=np.random.default_rng(seed); net=network(); target=network(); target.load_state_dict(net.state_dict()); opt=torch.optim.Adam(net.parameters(),lr=.0005); buf=deque(maxlen=20000); steps=0
        for ep in range(episodes):
            e=Replay(b,lag,float(rng.choice(COSTS)),dev); total=0
            while e.i<len(dev):
                s=norm(e.state()); first=e.i==0; q=dev[e.i]; baseline=b[1][(dev[0],0),q]['credit_loss']
                with torch.no_grad(): a=int(net(torch.tensor(s)).argmax())
                if rng.random()<max(.1,1-ep/max(1,episodes*.8)): a=int(rng.integers(3))
                if first: a=0
                row,done=e.step(a); total+=row['reward']; r=100*(baseline-row['total_cost']); ns=np.zeros(13,np.float32) if done else norm(e.state())
                if not first: buf.append((s,a,r,ns,done))
                if len(buf)>=32:
                    batch=[buf[i] for i in rng.choice(len(buf),32,replace=False)]; ss,aa,rr,nnn,dd=zip(*batch); ss=torch.tensor(np.stack(ss)); aa=torch.tensor(aa); rr=torch.tensor(rr,dtype=torch.float32); nnn=torch.tensor(np.stack(nnn)); dd=torch.tensor(dd,dtype=torch.float32)
                    with torch.no_grad(): y=rr+.95*(1-dd)*target(nnn).gather(1,net(nnn).argmax(1,keepdim=True)).squeeze(1)
                    loss=torch.nn.functional.smooth_l1_loss(net(ss).gather(1,aa[:,None]).squeeze(1),y); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); steps+=1
                    if steps%50==0: target.load_state_dict(net.state_dict())
            logs.append(dict(seed=seed,episode=ep,reward=total))
        agents.append(net.eval())
    return agents,mu,sd,ridge,logs

def evaluate54(b,lag,kind,dates,agents,mu,sd,ridge,threshold,cost,cut):
    rows=[]; policies=BASE+['Cost Ridge','Dueling Ensemble','Safe Dueling']+[f'Dueling {s}' for s in SEEDS]
    for policy in policies:
        e=Replay(b,lag,cost,dates); cumulative=0
        while e.i<len(dates):
            q=dates[e.i]; s=e.state(); z=np.clip((s-mu)/sd,-8,8).astype(np.float32); distance=float(np.sqrt(np.mean(((s-mu)/sd)**2))); ood=distance>threshold; fallback=False; disagreement=False
            with torch.no_grad(): values=np.stack([net(torch.tensor(z)).numpy() for net in agents]); votes=values.argmax(1)
            # Vote aggregation avoids averaging incomparable raw Q scales.
            vote_counts=np.bincount(votes,minlength=3); vote=int(vote_counts.argmax()); disagreement=len(set(votes))>1
            if q<cut: a=rule('Annual',s)
            elif policy in BASE: a=rule(policy,s)
            elif policy=='Cost Ridge': a=int(np.argmax(np.r_[0,ridge.predict(z[None])[0]-cost*3/STEP]))
            elif policy=='Safe Dueling':
                fallback=ood or vote_counts.max()<2; a=rule('Cost-adaptive PSI',s) if fallback else vote
            elif policy=='Dueling Ensemble': a=vote
            else: a=int(votes[SEEDS.index(int(policy.split()[-1]))])
            row,_=e.step(a)
            if q>=cut:
                cumulative+=row['reward']; rows.append(dict(model=kind,lag=lag,update_cost=cost,policy=policy,ood=int(ood),ood_distance=distance,ood_threshold=threshold,fallback=int(fallback),disagreement=int(disagreement),feedback_available=int(s[7]),delayed_auc=s[5] if s[7] else np.nan,cumulative_reward=cumulative,**row))
    return rows

def main():
    global STEP
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',default='v5_4_results'); p.add_argument('--jobs',type=int,default=4); p.add_argument('--episodes',type=int,default=300); p.add_argument('--quick',action='store_true'); p.add_argument('--step',type=int,choices=[1,3],default=1); a=p.parse_args(); STEP=a.step; out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1)
    d=load(a.data,False)
    if a.quick: d=d.groupby('month',group_keys=False).sample(frac=.2,random_state=9120)
    d.groupby('month').y.agg(['size','mean']).to_csv(out/'cohort_audit.csv'); rows=[]; logs=[]; audit=[]
    for kind in (['XGB'] if a.quick else ['XGB','LGBM']):
        for lag in ([36] if a.quick else [36,42,48]):
            b=bank(d,kind,lag,a.jobs); dates=b[0]; dev=[q for q in dates if q+STEP-1+lag<TEST]; split=int(len(dev)*.75); tr=dev[:split]; cal=dev[split:]; ok=len(tr)>=3 and len(cal)>=2
            audit.append(dict(model=kind,lag=lag,train_periods=len(tr),calibration_periods=len(cal),status='run' if ok else 'insufficient mature development periods')); pd.DataFrame(audit).to_csv(out/'development_audit.csv',index=False)
            if not ok: continue
            agents,mu,sd,ridge,log=train54(b,lag,tr,min(a.episodes,30) if a.quick else a.episodes); logs.extend(dict(model=kind,lag=lag,**r) for r in log)
            # Calibrate OOD on chronological held-out states, including warm-up.
            distances=[]
            for cost in COSTS:
                e=Replay(b,lag,cost,dev)
                while e.i<len(dev):
                    s=e.state()
                    if dev[e.i] in cal: distances.append(float(np.sqrt(np.mean(((s-mu)/sd)**2))))
                    e.step(rule('Annual',s))
            threshold=float(np.quantile(distances,.95)); np.savez(out/f'{kind}_{lag}_scale.npz',mu=mu,sd=sd,threshold=threshold)
            for seed,net in zip(SEEDS,agents): torch.save(net.state_dict(),out/f'{kind}_{lag}_{seed}.pt')
            for cost in ([.005] if a.quick else COSTS): rows.extend(evaluate54(b,lag,kind,dates,agents,mu,sd,ridge,threshold,cost,TEST))
            pd.DataFrame(rows).to_csv(out/'period_metrics.csv',index=False)
    pd.DataFrame(logs).to_csv(out/'training_rewards.csv',index=False)
    if not rows: raise RuntimeError('No eligible development split; see development_audit.csv')
    r=pd.DataFrame(rows); keys=['model','lag','update_cost','policy']; summary=r.groupby(keys).agg(auc=('auc','mean'),ks=('ks','mean'),brier=('brier','mean'),credit_loss=('credit_loss','mean'),total_cost=('total_cost','mean'),updates=('updated','sum'),reward=('reward','sum'),ood=('ood','mean'),fallback=('fallback','mean'),disagreement=('disagreement','mean')).reset_index(); summary.to_csv(out/'policy_summary.csv',index=False)
    rng=np.random.default_rng(9120); pairs=[]
    for k,g in r.groupby(keys[:-1]):
        for baseline in ['Frozen','Annual','PSI 0.20','Recency Quarterly','Cost Ridge']:
            ref=g[g.policy==baseline].set_index('month')
            for policy,h in g.groupby('policy'):
                delta=h.set_index('month')[['auc','total_cost']]-ref[['auc','total_cost']]; delta=delta.dropna().sort_index(); n=len(delta); block=min(n,max(1,3//STEP)); idx=(rng.integers(n,size=(1000,int(np.ceil(n/block)),1))+np.arange(block))%n; boot=delta.to_numpy()[idx.reshape(1000,-1)[:,:n]].mean(1)
                for i,m in enumerate(delta.columns): pairs.append(dict(model=k[0],lag=k[1],update_cost=k[2],policy=policy,baseline=baseline,metric=m,delta=delta[m].mean(),lo=np.quantile(boot[:,i],.025),hi=np.quantile(boot[:,i],.975),n=n))
    pd.DataFrame(pairs).to_csv(out/'paired_block_bootstrap.csv',index=False)
    for metric in ['auc','total_cost','cumulative_reward']:
        fig,ax=plt.subplots(figsize=(12,5)); sub=r[(r.model=='XGB')&(r.lag==36)&(r.update_cost==.005)]
        for name,g in sub.groupby('policy'): ax.plot(g.period,g[metric],marker='.',label=name)
        ax.tick_params(axis='x',rotation=45); ax.set_ylabel(metric); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=150); plt.close(fig)
    (out/'assumptions.json').write_text(json.dumps(dict(step=STEP,quick=a.quick,approval=.7,lgd=.6,cost='hypothetical quarterly rate scaled by 3/step; equal period exposure assumption',test='2015 exploratory previously examined',lag='assumed maturity, terminal accepted loans only',ood='95th percentile on chronological calibration states, heuristic',bootstrap='descriptive circular blocks, few independent periods',training='repeated historical trajectories, no independent synthetic markets',reward='100 times frozen loss minus policy total cost; evaluation negative total cost'),indent=2)); print(summary.to_string(index=False))
if __name__=='__main__': main()
