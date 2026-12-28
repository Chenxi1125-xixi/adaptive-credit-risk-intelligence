"""V6.1 historical research dashboard; compatible with V6.0 saved pipelines."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib
ROOT=Path(__file__).resolve().parent
NUM=['loan_amnt','annual_inc','dti','fico_range_low','delinq_2yrs','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc']
CAT=['home_ownership','purpose','emp_length']
LABELS=['Loan amount ($)','Annual income ($)','Debt-to-income ratio (%)','FICO score (lower bound)','Delinquencies in 2 years','Credit inquiries in 6 months','Open accounts','Public records','Revolving balance ($)','Revolving utilization (%)','Total accounts']
PRESETS={'Lower-risk example':[5000,100000,10,760,0,0,8,0,3000,15,15],'Baseline example':[10000,60000,18,700,0,1,10,0,8000,35,20],'Higher-risk example':[30000,35000,35,660,3,1,10,0,8000,90,20]}
COLORS=['#176B87','#E08A45','#64748B','#7C3AED','#159A80','#C24D61']
st.set_page_config(page_title='Credit Risk Intelligence | Research Lab',page_icon='📊',layout='wide')
st.markdown('''<style>[data-testid="stSidebar"]{border-right:1px solid #dbe4ed} [data-testid="stMetric"]{border:1px solid #dbe4ed;border-radius:12px;padding:16px;background:rgba(130,150,170,.05)} .block-container{padding-top:2.4rem;max-width:1450px} h1,h2,h3{letter-spacing:-.025em}</style>''',unsafe_allow_html=True)
@st.cache_data
def read(name): return pd.read_csv(ROOT/'data'/name)
@st.cache_resource
def scorer(name,stamp): return joblib.load(ROOT/'models'/f'{name}.joblib')
def load(name):
 p=ROOT/'models'/f'{name}.joblib'; return scorer(name,p.stat().st_mtime_ns)
def chart(fig):
 fig.update_layout(template='plotly_white',font=dict(family='Arial',size=13),margin=dict(l=20,r=20,t=55,b=25),legend_title_text=''); st.plotly_chart(fig,width="stretch")
def line(frame,y,title): chart(px.line(frame.sort_values('period'),x='period',y=y,color='policy',markers=True,title=title,color_discrete_sequence=COLORS))
def local_contributions(pipe,row,name):
 prep=pipe.named_steps['prep']; model=pipe.named_steps['model']; arr=prep.transform(row); names=prep.get_feature_names_out();
 if name=='XGB':
  import xgboost as xgb
  c=model.get_booster().predict(xgb.DMatrix(arr),pred_contribs=True)[0]
 else: c=np.asarray(model.booster_.predict(arr,pred_contrib=True))[0]
 if len(c)!=len(names)+1: raise ValueError('Unexpected contribution shape')
 grouped={f:0. for f in NUM+CAT}
 for n,v in zip(names,c[:-1]):
  raw=n.split('__',1)[-1]; raw=raw.removeprefix('missingindicator_'); matches=[f for f in grouped if raw==f or raw.startswith(f+'_')]; key=max(matches,key=len) if matches else raw; grouped[key]=grouped.get(key,0)+float(v)
 return pd.DataFrame({'feature':list(grouped),'contribution':list(grouped.values())}),float(c[-1])
st.sidebar.title('RISK / LAB')
page=st.sidebar.radio('Workspace',['Executive overview','Credit risk scoring','Data drift monitoring','Model explainability','RL decision center','Business optimization'])
d=read('period_metrics.csv'); cost=st.sidebar.selectbox('Update cost λ',sorted(d.update_cost.unique()),index=2,format_func=lambda v:f'{v:.3f}'); x=d[d.update_cost.eq(cost)].copy(); p=read('cost_pareto.csv'); p=p[p.update_cost.eq(cost)].copy()
st.sidebar.caption('2015 exploratory replay • XGBoost • assumed 36-month label delay. Costs are modeled proxies.')
st.title(page); st.caption('ADAPTIVE CREDIT RISK INTELLIGENCE / V6.1 • Historical LendingClub research prototype — not for lending decisions')
if page=='Executive overview':
 a,b,c,e=st.columns(4); a.metric('2015 loans',f'{x[x.policy.eq("Frozen")].n.sum():,}'); b.metric('Policies',x.policy.nunique()); c.metric('Best mean AUC',f'{p.auc.max():.4f}'); e.metric('Lowest modeled cost',f'{p.cost.min():.2%}')
 st.subheader('Historical discrimination'); sel=st.multiselect('Compare policies',sorted(x.policy.unique()),default=['Frozen','Annual','Recency Quarterly','Dueling Ensemble']); line(x[x.policy.isin(sel)],'auc','Monthly AUC'); st.dataframe(p[['policy','auc','cost','updates']].sort_values('cost'),hide_index=True)
 st.info('Historical accepted loans with terminal outcomes only. The 2015 replay is exploratory, not independent validation.')
elif page=='Credit risk scoring':
 st.warning('Illustrative historical charge-off estimates, not calibrated for present-day borrowers. Never use for real approvals.')
 available=[n for n in ['XGB','LGBM'] if (ROOT/'models'/f'{n}.joblib').exists()]
 if not available: st.info('Train models with the existing train.py first.'); st.stop()
 preset=st.selectbox('Illustrative borrower profile',list(PRESETS),index=1)
 if st.button('Load example') or 'profile_initialized' not in st.session_state:
  for f,v in zip(NUM,PRESETS[preset]): st.session_state['input_'+f]=float(v)
  st.session_state['profile_initialized']=True; st.session_state.pop('score_row',None)
 with st.form('borrower'):
  cols=st.columns(3); vals={}
  for i,(f,label) in enumerate(zip(NUM,LABELS)): vals[f]=cols[i%3].number_input(label,min_value=0.,key='input_'+f,step=1.)
  a,b,c=st.columns(3); vals['home_ownership']=a.selectbox('Home ownership',['RENT','MORTGAGE','OWN','OTHER']); vals['purpose']=b.selectbox('Purpose',['debt_consolidation','credit_card','home_improvement','other','major_purchase']); vals['emp_length']=c.selectbox('Employment length',['10+ years','5 years','1 year','< 1 year','Missing']); submitted=st.form_submit_button('Compare model estimates',type='primary')
 if submitted: st.session_state['score_row']=vals
 if 'score_row' in st.session_state:
  row=pd.DataFrame([st.session_state['score_row']]); st.caption('Results correspond to the last submitted profile. Submit again after edits.')
  cols=st.columns(len(available)); probs={}
  for col,name in zip(cols,available):
   try:
    prob=float(load(name).predict_proba(row)[0,1]); probs[name]=prob
    with col:
     st.metric(name+' estimated charge-off',f'{prob:.2%}'); fig=go.Figure(go.Indicator(mode='gauge+number',value=prob*100,number={'suffix':'%'},gauge={'axis':{'range':[0,100]},'bar':{'color':'#176B87'}})); fig.update_layout(height=230); chart(fig)
   except Exception as exc: col.error(f'{name}: {exc}')
  if len(probs)==2: st.caption(f'Absolute model difference: {abs(probs["XGB"]-probs["LGBM"])*100:.2f} percentage points.')
  if probs:
   name=st.selectbox('Explain submitted prediction',list(probs));
   try:
    f,base=local_contributions(load(name),row,name); f['magnitude']=f.contribution.abs(); f=f.nlargest(12,'magnitude').sort_values('contribution'); chart(px.bar(f,x='contribution',y='feature',orientation='h',color=f.contribution.gt(0).map({True:'Raises log-odds',False:'Lowers log-odds'}),color_discrete_map={'Raises log-odds':'#C24D61','Lowers log-odds':'#176B87'},title='Individual tree SHAP contributions (log-odds)')); st.caption(f'Baseline log-odds: {base:.3f}. One-hot contributions grouped by original feature. Not causal effects.')
   except Exception as exc: st.warning(f'Individual explanation unavailable: {exc}')
 if (ROOT/'models'/'scorer_metrics.csv').exists(): st.dataframe(pd.read_csv(ROOT/'models'/'scorer_metrics.csv'),hide_index=True)
elif page=='Data drift monitoring':
 f=read('feature_drift.csv'); st.caption('V4 quarterly feature PSI, separate from V5.4 monthly replay. Thresholds are illustrative heuristics.'); a,b=st.columns(2); m=a.selectbox('Model',sorted(f.model.unique())); f=f[f.model.eq(m)]; policy=b.selectbox('Policy',sorted(f.policy.unique())); f=f[f.policy.eq(policy)].copy(); f['alert']=np.select([f.psi>=.25,f.psi>=.10],['High','Watch'],default='Low'); a,b,c=st.columns(3); a.metric('High PSI observations',int((f.psi>=.25).sum())); b.metric('Watch observations',int(f.alert.eq('Watch').sum())); c.metric('Maximum PSI',f'{f.psi.max():.3f}'); heat=f.pivot_table(index='feature',columns='quarter',values='psi'); chart(px.imshow(heat,aspect='auto',color_continuous_scale='YlOrRd',title='Feature PSI heatmap')); st.dataframe(f.sort_values('psi',ascending=False),hide_index=True)
elif page=='Model explainability':
 st.caption('V4 global SHAP; models differ from the V6 scorer. For individual explanations use Credit risk scoring.'); m=st.selectbox('Historical model',['XGB','LGBM']); f=read(m+'_shap.csv').nlargest(15,'mean_abs_shap').sort_values('mean_abs_shap'); chart(px.bar(f,x='mean_abs_shap',y='feature',orientation='h',title='Global mean absolute SHAP',color_discrete_sequence=COLORS)); st.caption('Importance is not a causal effect.')
elif page=='RL decision center':
 st.warning('Experimental historical replay. OOD triggered for all observed V5.4 states; safe policy reverted to cost-adaptive PSI. No live recommendation.'); sel=st.multiselect('Policies',sorted(x.policy.unique()),default=['Frozen','Dueling Ensemble','Safe Dueling']); z=x[x.policy.isin(sel)].copy(); line(z,'cumulative_reward','Cumulative reward'); z['decision']=z.action.map({0:'Keep',1:'Retrain',2:'Recency'}); chart(px.scatter(z,x='period',y='policy',color='decision',title='Historical actions',color_discrete_sequence=COLORS)); st.dataframe(z[['period','policy','decision','delayed_auc','ood_distance','ood_threshold','fallback']],hide_index=True); st.caption('Keep retains the model; Retrain refreshes historical training; Recency emphasizes recent mature observations. OOD is a safety diagnostic, not a proven drift detector.')
else:
 a,b=st.columns(2); a.metric('Minimum modeled cost',f'{p.cost.min():.2%}'); b.metric('Maximum mean AUC',f'{p.auc.max():.4f}'); p['cost_pct']=p.cost*100; p['frontier']=p.pareto.map({True:'Non-dominated',False:'Dominated'}); fig=px.scatter(p,x='cost_pct',y='auc',color='frontier',hover_name='policy',size=p.updates+1,labels={'cost_pct':'Modeled cost (%)','auc':'Mean monthly AUC'},title='Cost–AUC trade-off',color_discrete_sequence=COLORS); front=p[p.pareto].sort_values('cost_pct').drop_duplicates(['cost_pct','auc']); fig.add_trace(go.Scatter(x=front.cost_pct,y=front.auc,mode='lines',name='Pareto frontier',line={'dash':'dot','color':'#176B87'})); chart(fig); st.dataframe(p.drop(columns=['cost_pct','frontier']).sort_values('cost'),hide_index=True); st.download_button('Download filtered comparison',p.to_csv(index=False),'comparison.csv'); q=read('paired_exploratory.csv'); st.subheader('Exploratory paired block bootstrap'); st.dataframe(q[q.update_cost.eq(cost)],hide_index=True); st.caption('Only 12 historical months; intervals are exploratory. No demonstrated DQN superiority.')
