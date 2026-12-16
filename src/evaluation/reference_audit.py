"""Recheck on a public data directory. Stdout is a JSON record, no private inputs."""
import sys,json,io
from pathlib import Path
import pandas as pd,numpy as np,sklearn,lightgbm,h5py
from sklearn.metrics import f1_score,roc_auc_score,roc_curve,balanced_accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
r=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(r/'src/models'))
from reference import model
def csv(f):return pd.read_csv(r/f)
m=csv("data_dictionary/capture_index.csv").set_index("sample_id",verify_integrity=True)
columns=json.loads((r/"data_dictionary/feature_columns.json").read_text())
X=csv('data/structured_features_3355.csv').set_index('sample_id').loc[m.index,columns]
low=csv('data/structured_features_2224_low_ber.csv').set_index('sample_id')
assert len(low)==2224 and np.allclose(low[columns],X.loc[low.index])
C=['distance_km','modulation','launch_power_dbm']
cells=m[C].apply(tuple,axis=1)
N=m.diagnosis_label.eq('normal')
openw=N&m.wss_bandwidth_ghz.isna()
w75=N&m.wss_bandwidth_ghz.eq(75)
assert openw.sum()==682 and w75.sum()==120
shared=set(cells[openw])&set(cells[w75]);sel=cells.isin(shared)
A=m.index[openw&sel];B=m.index[w75&sel]
assert (len(A),len(B),len(shared))==(193,120,12)
assert m.loc[N&sel].groupby(C).g_config.nunique().eq(1).all()
no7=[s for s in columns if not s.startswith(('power_','skew_'))]
feat={'all':columns,'noPSD':columns[:26],'no7':no7,'no13':no7[:-6],'PSD':columns[-6:],'seven':[s for s in columns if s not in no7]}
assert sum(s.startswith("psd_") for s in columns[-6:])==6
rec={'version':[lightgbm.__version__,sklearn.__version__]}
res=rec['checks']={}
preds={};saved=[]
def calc(key,sets,x=X,y=m.diagnosis_label,drop=(),expected=None):
 out=[]
 for fold,tr,te in sets:
  tr=tr[~tr.isin(drop)]
  assert not set(tr)&set(te) and not set(m.loc[tr].g_config)&set(m.loc[te].g_config)
  fit=model('lightgbm').fit(x.loc[tr],y.loc[tr])
  prob=fit.predict_proba(x.loc[te])
  cls=fit.classes_
  yp=cls[prob.argmax(1)]
  out.append(pd.DataFrame(dict(y=y.loc[te],pred=yp,score=prob[:,list(cls).index('fault' if len(cls)==2 else 'edfa')],fold=str(fold)),index=te))
 d=pd.concat(out,verify_integrity=True).sort_index()
 preds[key]=d
 if expected is not None:
  assert set(expected.index)==set(d.index)
  assert (d.y==expected.loc[d.index].y_true).all()
  assert (d.pred==expected.loc[d.index].y_pred).all(),key
 yy=d.y.ne('normal');al=d.pred.ne('normal')
 a={'n':len(d),'macro':f1_score(d.y,d.pred,average='macro'),'fa':al[~yy].mean(),'md':(~al[yy]).mean(),'replayed':expected is not None}
 if 'fault' in set(d.y):
  fpr,tpr,_=roc_curve(yy,d.score)
  a.update(f1=f1_score(yy,al),auc=roc_auc_score(yy,d.score),fa5=min(fpr[tpr>=.95]))
 if N.loc[d.index].any():
  a['alarms']=[[int(al.loc[ix.intersection(d.index)].sum()),len(ix.intersection(d.index))] for ix in [A,B]]
 res[key]=a
 return d
for cohort in ['full','low_ber']:
 for task in ['baseline_lightgbm','binary_any','binary_edfa','binary_wss_offset','binary_wss_bandwidth','binary_attenuation','pairwise_distance_F32','pairwise_distance_no_spectral','common_support','holdout_exact_cell','holdout_lp_id','ablation_no_power','ablation_power_only','acquisition_day_proxy','metadata_control']:
  f=r/'splits'/cohort/task/'members.csv'
  if not f.exists():continue
  mem=pd.read_csv(f,dtype={'fold':str})
  assert (mem.g_config.to_numpy()==m.loc[mem.sample_id].g_config.to_numpy()).all()
  ex=csv(f'predictions/{cohort}/{task}/predictions.csv').set_index('sample_id')
  sets=[(k,*[g.loc[g.partition==part,'sample_id'] for part in ['train','test']]) for k,g in mem.groupby('fold')]
  y=m.diagnosis_label if not task.startswith('binary') else m.diagnosis_label.where(N,'fault')
  x={'pairwise_distance_no_spectral':X[columns[:26]],'ablation_no_power':X[columns[3:]],'ablation_power_only':X[columns[:3]]}.get(task,X)
  if task=='metadata_control': x=m[C].assign(modulation=m.modulation.map({'QPSK':0,'16QAM':1,'64QAM':2})).fillna(-99)
  key=cohort+'/'+task
  u=calc(key,sets,x,y,expected=ex)
  if task.startswith('binary'):saved.append(u.assign(cohort=cohort,task=task))
  if task in ['baseline_lightgbm','binary_edfa']:
   for name in (['noPSD','no7','no13','PSD'] if task=='baseline_lightgbm' else ['no7']):
    calc(key+'/'+name,sets,X[feat[name]],y)
  if cohort=='full' and task in ['baseline_lightgbm','binary_any']:
   remove=m.index[N&((m.distance_km>=1600)|m.modulation.eq('64QAM'))]
   assert len(remove)==293
   calc(key+'/3062',[(i,tr,te[~te.isin(remove)]) for i,tr,te in sets],x,y,remove)
   if task=='baseline_lightgbm':
    for name,rm in [('drop75',B),('dropOpen',A)]:calc(key+'/'+name,sets,x,y,rm)
 print(cohort,'complete',file=sys.stderr,flush=True)
def indices(mask):return pd.Series(m.index[mask])
fset=m.modulation.isin(['16QAM','QPSK'])&m.distance_km.isin([640,960])&m.launch_power_dbm.isin([1,3])
assert fset.sum()==1488
for i,vec in enumerate([[1,1,1,1],[3,3,1,1],[3,1,3,1],[3,1,1,3]]):
 side=pd.Series(False,index=m.index)
 for (km,fmt),lp in zip([(640,'16QAM'),(960,'16QAM'),(640,'QPSK'),(960,'QPSK')],vec):
  side|=cells.isin([(km,fmt,lp)])
 assert side.sum()==744
 for name in ['all','no7']:
  d=calc('same_day'+str(i)+name,[(j,indices(fset&~mask),indices(fset&mask)) for j,mask in enumerate([side,~side])],X[feat[name]])
  if not i:rec['directions'+name]=[f1_score(v.y,v.pred,average='macro') for _,v in d.groupby('fold')]
rec['detectors']={}
for task,positive in [('70GHz',m.wss_bandwidth_ghz.eq(70)),('4GHz',m.wss_offset_ghz.eq(4)),('1dB',m.diagnosis_label.eq('edfa')&m.severity_value_db.eq(1))]:
 cc=shared&set(cells[positive]);use=cells.isin(cc)&(positive|N)
 for trname,ref in [('both',N),('open',openw),('75',w75)]:
  rows=[]
  for cell in sorted(cc):
   tr=use&~cells.isin([cell])&(positive|ref);te=use&cells.isin([cell])
   assert set(m.loc[tr].g_config).isdisjoint(m.loc[te].g_config)
   fit=model('lightgbm').fit(X.loc[tr],positive[tr].astype(int))
   rows.append(pd.Series(fit.predict_proba(X.loc[te])[:,1],index=m.index[te]))
  val=pd.concat(rows,verify_integrity=True)
  rec['detectors'][task+trname]=[]
  for test in [openw,w75]:
   ix=m.index[use&(positive|test)]
   aucs=[roc_auc_score(positive.loc[g.index],g) for _,g in val.loc[ix].groupby(cells.loc[ix])]
   rec['detectors'][task+trname].append([len(cc),sum(use&test),sum(use&positive),roc_auc_score(positive.loc[ix],val.loc[ix]),sum(val.loc[m.index[use&test]]>.5),sum(val.loc[m.index[use&positive]]<=.5),np.mean(aucs)])
rec["probe"]={}
idx=N&sel
for name,cols in feat.items():
 for reg in [1.,.1,10.]:
  au=[];out=[]
  for k in sorted(shared):
   tr=idx&~cells.isin([k]);te=idx&cells.isin([k])
   clf=make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",C=1/reg,solver="lbfgs",max_iter=5000,tol=1e-11))
   clf.fit(X.loc[tr,cols],w75[tr]);v=clf.decision_function(X.loc[te,cols])
   au.append(roc_auc_score(w75[te],v))
   out.append(pd.Series(v,index=m.index[te]))
  val=pd.concat(out,verify_integrity=True)
  rec["probe"][name+str(reg)]=[np.mean(au),balanced_accuracy_score(w75.loc[val.index],val>0),au]
base=preds['full/baseline_lightgbm'].pred
rec['flips']={}
for tag in ['noPSD','no7','no13']:
 v=preds['full/baseline_lightgbm/'+tag].pred
 rec['flips'][tag]=[]
 for ix in [A,B]:
  new=(base[ix]=='normal')&(v[ix]!='normal')
  fix=(base[ix]!='normal')&(v[ix]=='normal')
  rec['flips'][tag].append([new.sum(),fix.sum(),v[ix].value_counts().to_dict(),v[ix][new].value_counts().to_dict()])
path=r/'data/tensors/shard.h5'
with h5py.File(path if path.exists() else io.BytesIO(b''.join(f.read_bytes() for f in sorted(path.parent.glob('shard.h5.part-*'))))) as h:
 ix=m.tensor_index.to_numpy()
 assert (h['sample_id'][:][ix].astype(str)==m.index).all()
 P=h['psd_seq'][:][ix].astype(float)
f=(np.arange(512)-256)*.5+7.5/32
V=P[:,:2].mean(1);V-=V[:,abs(f)<20].mean(1)[:,None]
rec['cell']=[]
for k in sorted(shared):
 g=cells.isin([k])
 s=[m.index[mask&g] for mask in [openw,w75]]
 edge=[]
 for top in [36,35]:
  band=(abs(f)>=33)&(abs(f)<top)
  edge.append(V[(g&w75).values][:,band].mean()-V[(g&openw).values][:,band].mean())
 rec['cell'].append([*k,*edge,*[len(u) for u in s],*[base[u].ne("normal").sum() for u in s]])
if len(sys.argv)>2:
 dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True)
 pd.concat(saved).to_csv(dest/'binary.csv')
 pd.DataFrame({k:v.pred for k,v in preds.items()}).to_csv(dest/'predictions.csv')
 (dest/'local.json').write_text(json.dumps(rec,default=float,indent=2))
print(json.dumps(rec,default=float))
