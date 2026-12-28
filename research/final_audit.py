import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--metrics',default='period_metrics.csv');p.add_argument('--out',default='audit_results');a=p.parse_args();o=Path(a.out);o.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(a.metrics); keys=['model','lag','update_cost']; assert not d.duplicated(keys+['policy','month']).any(); assert np.allclose(d.total_cost,d.credit_loss+3*d.update_cost*d.updated); assert np.allclose(d.reward,-d.total_cost)
 s=d.groupby(keys+['policy'],as_index=False).agg(auc=('auc','mean'),cost=('total_cost','mean'),loss=('credit_loss','mean'),updates=('updated','sum'),ood=('ood','mean'),fallback=('fallback','mean'));s['pareto']=False
 pairs=[];rng=np.random.default_rng(9120)
 for k,g in s.groupby(keys):
  for i,r in g.iterrows():
   s.loc[i,'pareto']=not ((g.auc>=r.auc-1e-12)&(g.cost<=r.cost+1e-12)&((g.auc>r.auc+1e-12)|(g.cost<r.cost-1e-12))).any()
  h=d[(d.model==k[0])&(d.lag==k[1])&(d.update_cost==k[2])]; x=h[h.policy=='Dueling Ensemble'].set_index('month')
  for ref in ['Frozen','Annual','Quarterly','Recency Quarterly','Cost Ridge','Cost-adaptive PSI']:
   y=h[h.policy==ref].set_index('month'); z=x[['auc','total_cost']].join(y[['auc','total_cost']],lsuffix='_a',rsuffix='_b',how='inner').sort_index(); n=len(z)
   if not n: continue
   idx=((rng.integers(n,size=(5000,int(np.ceil(n/3)),1))+np.arange(3))%n).reshape(5000,-1)[:,:n]
   for metric in ['auc','total_cost']:
    v=(z[metric+'_a']-z[metric+'_b']).to_numpy();lo,hi=np.quantile(v[idx].mean(1),[.025,.975]);pairs.append(dict(model=k[0],lag=k[1],update_cost=k[2],reference=ref,metric=metric,delta=v.mean(),lo=lo,hi=hi,n=n))
 s.to_csv(o/'cost_pareto.csv',index=False);pd.DataFrame(pairs).to_csv(o/'paired_exploratory.csv',index=False)
 d.assign(excess=d.ood_distance-d.ood_threshold).groupby(keys+['policy'],as_index=False).agg(distance_min=('ood_distance','min'),distance_max=('ood_distance','max'),threshold=('ood_threshold','first'),excess_min=('excess','min'),ood_rate=('ood','mean'),fallback_rate=('fallback','mean')).to_csv(o/'ood_audit.csv',index=False)
 d[d.policy.str.match(r'Dueling (42|123|2026)$')].groupby(keys+['policy'],as_index=False).agg(auc=('auc','mean'),cost=('total_cost','mean'),updates=('updated','sum')).to_csv(o/'seed_stability.csv',index=False)
 for (model,lag),g in s.groupby(['model','lag']):
  fig,ax=plt.subplots(figsize=(9,5));
  for name in ['Frozen','Annual','Quarterly','Recency Quarterly','Dueling Ensemble','Cost Ridge','Cost-adaptive PSI']:
   t=g[g.policy==name].sort_values('update_cost');ax.plot(t.update_cost,t.cost,marker='o',label=name)
  ax.set(xlabel='Hypothetical update cost',ylabel='Mean total cost');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(o/f'{model}_{lag}_cost.png',dpi=150);plt.close(fig)
 print(s[s.pareto].to_string(index=False))
if __name__=='__main__':main()
