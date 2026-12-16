"""Leave out a whole operating cell; score the same fold twice, changing the negative set only."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/'src/models'))
from reference import model
from sklearn.metrics import roc_auc_score
out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(root/'data_dictionary/capture_index.csv').set_index("sample_id")
cols=json.loads((root/'data_dictionary/feature_columns.json').read_text())
x=pd.read_csv(root/'data/structured_features_3355.csv').set_index('sample_id').loc[d.index,cols]
cells=d[['distance_km','modulation','launch_power_dbm']].apply(tuple,axis=1)
n=d.diagnosis_label.eq('normal')
op=n&d.wss_bandwidth_ghz.isna()
nom=n&d.wss_bandwidth_ghz.eq(75)
assert (op|nom).equals(n) and op.sum()==682 and nom.sum()==120
rows=[];scores=[]
for tag,pos in [('70 GHz',d.wss_bandwidth_ghz.eq(70)),('+4 GHz',d.wss_offset_ghz.eq(4)),('EDFA −1 dB',d.diagnosis_label.eq("edfa")&d.severity_value_db.eq(1))]:
 cc=set(cells[op])&set(cells[nom])&set(cells[pos])
 use=(n|pos)&cells.isin(cc)
 parts=[]
 for cell in sorted(cc):
  te=use&cells.isin([cell]);tr=use&~te
  assert set(d.g_config[te]).isdisjoint(d.g_config[tr])
  clf=model('lightgbm').fit(x[tr],pos[tr].astype(int))
  parts.append(pd.Series(clf.predict_proba(x[te])[:,1],index=d.index[te]))
 score=pd.concat(parts,verify_integrity=True).reindex(d.index[use])
 assert score.notna().all()
 scores.append(pd.DataFrame(dict(task=tag,score=score,series=np.where(op[use],'open',np.where(nom[use],'75 GHz','fault')),cell=cells[use].map(str))))
 for name,ref in [('open',op),('75 GHz',nom)]:
  test=use&(pos|ref);u=score.loc[d.index[test]]
  rows.append([tag,name,len(cc),sum(test&ref),sum(test&pos),roc_auc_score(pos[test],u),sum(u[ref[test]]>.5),sum(u[pos[test]]<=.5)])
z=pd.DataFrame(rows,columns=['setting','reference','cells','normals','faults','auc','fa','md'])
print(z.to_string(index=False))
z.to_csv(out/'matched_auc.csv',index=False)
pd.concat(scores).to_csv(out/'matched_scores.csv',index_label='sample_id')
