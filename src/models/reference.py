"""Refit from capture labels and fixed splits, or verify published predictions."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score,accuracy_score

ROOT=Path(__file__).resolve().parents[2]
SEED=20260911
def model(name):
    if name=='logistic_regression':return make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000,class_weight='balanced',random_state=SEED))
    if name=='random_forest':return RandomForestClassifier(n_estimators=300,class_weight='balanced',n_jobs=4,random_state=SEED)
    if name=='mlp':return make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(64,32),alpha=.001,batch_size=64,learning_rate_init=.001,max_iter=1000,early_stopping=False,random_state=SEED))
    if name=='lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=15,class_weight='balanced',n_jobs=4,random_state=SEED,verbosity=-1)
    raise ValueError(name)

def scores(p):
    n=p.y_true.eq('normal');pn=p.y_pred.eq('normal')
    out={'n':len(p),'macro_f1':f1_score(p.y_true,p.y_pred,average='macro'),'accuracy':accuracy_score(p.y_true,p.y_pred),'normal_false_alarm':float((~pn[n]).mean()),'fault_missed_detection':float(pn[~n].mean())}
    if set(p.y_true)=={'normal','fault'}:out['fault_f1']=f1_score(p.y_true,p.y_pred,pos_label='fault')
    return out

def task_labels(meta, experiment):
    labels = meta['diagnosis_label'].copy()
    if labels.isna().any() or not labels.index.is_unique:
        raise ValueError('Expected one diagnosis label per capture')
    if experiment.startswith('binary_'):
        return labels.where(labels.eq('normal'), 'fault')
    if experiment == 'sensitivity_70_normal':
        return labels.mask(labels.eq('wss_bandwidth') & meta.wss_bandwidth_ghz.eq(70), 'normal')
    return labels

def fixed_members(meta, cohort, experiment):
    path = ROOT / 'splits' / cohort / experiment / 'members.csv'
    m = pd.read_csv(path, dtype={'fold': str})
    if (m.empty or m.isna().any().any() or not m.partition.isin(['train', 'test']).all()
            or m.duplicated(['fold', 'sample_id']).any()
            or m.loc[m.partition.eq('test'), 'sample_id'].duplicated().any()):
        raise ValueError(f'Invalid fold membership: {path}')
    groups = m.sample_id.map(meta.g_config)
    if groups.isna().any() or (experiment != 'sensitivity_70_normal' and not groups.eq(m.g_config).all()):
        raise ValueError(f'Invalid capture or configuration: {path}')
    for fold, rows in m.groupby('fold', sort=False):
        tr, te = rows.partition.eq('train'), rows.partition.eq('test')
        if not tr.any() or not te.any():
            raise ValueError(f'Empty partition in fold {fold}: {path}')
        if experiment != 'capture_random_lightgbm':
            # The sensitivity analysis merges groups. Check both ID schemes.
            for ids in (rows.g_config, groups.loc[rows.index]):
                if set(ids[tr]).intersection(ids[te]):
                    raise ValueError(f'Configuration overlap in fold {fold}: {path}')
    return m

def run(cohort,experiment,name='lightgbm'):
    frame=pd.read_csv(ROOT/'data'/('structured_features_3355.csv' if cohort=='full' else 'structured_features_2224_low_ber.csv')).set_index('sample_id')
    meta=pd.read_csv(ROOT/'data_dictionary/capture_index.csv').set_index('sample_id')
    meta=meta.loc[frame.index]
    if not frame.index.is_unique or not frame.diagnosis_label.eq(meta.diagnosis_label).all():
        raise ValueError('Feature table and capture index disagree')
    frame['target']=task_labels(meta,experiment)
    members=fixed_members(meta,cohort,experiment)
    features=json.loads((ROOT/'data_dictionary/feature_columns.json').read_text())
    if experiment.endswith('metadata_control'):
        x=meta.reindex(frame.index)[['distance_km','modulation','launch_power_dbm']].copy()
        x['modulation']=x.modulation.map({'QPSK':0,'16QAM':1,'64QAM':2})
        x=x.fillna(-99)
    else:
        if experiment=='ablation_power_only':features=[c for c in features if c.startswith('power_')]
        if experiment=='ablation_no_power':features=[c for c in features if not c.startswith('power_')]
        if experiment=='pairwise_distance_no_spectral':features=[c for c in features if not c.startswith('psd_')]
        x=frame[features]
    arrays=None
    if experiment.startswith('modality_'):
        import h5py
        mode=experiment[len('modality_'):]
        target=ROOT/'data/tensors/shard.h5'
        if not target.exists():raise FileNotFoundError('First run scripts/rebuild_tensor_shard.py')
        with h5py.File(target) as h:
            ids=[v.decode() if isinstance(v,bytes) else str(v) for v in h['sample_id'][:]]
            lookup={v:i for i,v in enumerate(ids)}
            arrays=h['psd_seq' if mode=='F32_plus_psd' else mode][:]
    records=[]
    for fold,m in members.groupby('fold',sort=False):
        tr=m.loc[m.partition.eq('train'),'sample_id'];te=m.loc[m.partition.eq('test'),'sample_id']
        y=frame.loc[tr,'target']
        if arrays is not None:
            from sklearn.decomposition import PCA
            xt=arrays[[lookup[s] for s in tr]].reshape(len(tr),-1)
            xe=arrays[[lookup[s] for s in te]].reshape(len(te),-1)
            sc=StandardScaler();xt=sc.fit_transform(xt);xe=sc.transform(xe)
            pc=PCA(n_components=min(64,len(tr)-1,xt.shape[1]),svd_solver='randomized',random_state=SEED)
            xt=pc.fit_transform(xt);xe=pc.transform(xe)
            if mode=='F32_plus_psd':
                sf=StandardScaler();xt=np.c_[xt,sf.fit_transform(frame.loc[tr,features])];xe=np.c_[xe,sf.transform(frame.loc[te,features])]
            est=LogisticRegression(max_iter=5000,class_weight='balanced',random_state=SEED);est.fit(xt,y);yp=est.predict(xe)
        else:
            est=model(name);kw={'mlpclassifier__sample_weight':compute_sample_weight('balanced',y)} if name=='mlp' else {}
            est.fit(x.loc[tr],y,**kw)
            yp=est.predict(x.loc[te])
        records.extend({'sample_id':sid,'fold':fold,'y_true':frame.loc[sid,'target'],'y_pred':pred} for sid,pred in zip(te,yp))
    p=pd.DataFrame(records);dest=ROOT/'reproduction/reruns'/cohort/experiment;dest.mkdir(parents=True,exist_ok=True)
    p.to_csv(dest/'predictions.csv',index=False)
    result=scores(p);(dest/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));return result

def verify():
    rows=[]
    index=pd.read_csv(ROOT/'data_dictionary/capture_index.csv').set_index('sample_id')
    splits=sorted((ROOT/'splits').glob('*/*/members.csv'))
    if not splits:raise ValueError('No fixed splits found')
    for split in splits:
        cohort, experiment = split.parent.relative_to(ROOT/'splits').parts
        meta = index.loc[index.low_ber] if cohort == 'low_ber' else index
        labels = task_labels(meta, experiment)
        members = fixed_members(meta, cohort, experiment)
        f = ROOT / 'predictions' / cohort / experiment / 'predictions.csv'
        p = pd.read_csv(f, dtype={'fold': str})
        keys = ['sample_id', 'fold', 'g_config']
        test = members.loc[members.partition.eq('test'), keys]
        if not p.sample_id.is_unique or set(map(tuple, p[keys].values)) != set(map(tuple, test.values)):
            raise ValueError(f'Prediction rows do not match test membership: {f}')
        if not p.y_true.eq(p.sample_id.map(labels)).all():
            raise ValueError(f'True labels do not match the capture index and task: {f}')
        r=scores(p);r['experiment']=str(f.relative_to(ROOT/'predictions').parent)
        metric=ROOT/'metrics'/f.relative_to(ROOT/'predictions').parent/'metrics.csv'
        if metric.exists():
            m=pd.read_csv(metric);m=m[m.fold.astype(str).eq('pooled')].iloc[0]
            for key,value in r.items():
                if key in m.index:
                    if not np.isclose(value,m[key],rtol=0,atol=1e-10):
                        raise ValueError(f'Saved metric mismatch: {f.relative_to(ROOT)} / {key}')
        rows.append(r)
    out=ROOT/'reproduction/reruns/verification_metrics.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    print(f'Verified {len(rows)} saved prediction sets; no model fitting.');return rows

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--cohort',choices=['full','low_ber'],default='full');a.add_argument('--experiment',default='baseline_lightgbm');a.add_argument('--model',default='lightgbm');a.add_argument('--verify',action='store_true');args=a.parse_args()
    verify() if args.verify else run(args.cohort,args.experiment,args.model)
