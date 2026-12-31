from pathlib import Path
import csv
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, f1_score

root=Path(__file__).resolve().parent
t=root/'tables'; d=root/'data'
pred=pd.read_csv(d/'15_evaluation_predictions.csv').query("set=='test'")
dups=pd.read_csv(d/'02_exact_cif_duplicate_records.csv')
cross=dups.groupby('cif_sha256').set.nunique()
excluded=dups[(dups.cif_sha256.isin(cross[cross>1].index))&(dups.set=='test')].id
clean=pred.loc[~pred.id.isin(excluded)]
models=['Text fusion','PU calibrated','Final fusion','Text-only refit']
rows=[]
for set_name,q in [('All fixed Test',pred),('Exclude exact cross-split CIF duplicates',clean)]:
    y=q.label.to_numpy()
    for m in models:
        p=q[m].to_numpy()
        rows.append(dict(test_subset=set_name,n=len(q),model=m,auc=roc_auc_score(y,p),
                         ap=average_precision_score(y,p),nll=log_loss(y,np.clip(p,1e-7,1-1e-7)),f1=f1_score(y,p>=.5)))
pd.DataFrame(rows).to_csv(t/'Table_S7_exact_duplicate_sensitivity.csv',index=False)
dataset=pd.read_csv(d/'01_structures.csv')
assert len(dataset)==12403 and dataset.sample_id.is_unique
n=len(pd.read_csv(d/'07_pu_membership_original_order.csv'))
assert n==30*(7290+2481+2481)
single_path=t/'Table_2_single_models.csv'
s8=t/'Table_S8_BERT_comparison.csv'
singles=pd.read_csv(single_path,float_precision='round_trip')
if set(singles.family)=={'Decision'}:
    singles=pd.read_csv(s8,float_precision='round_trip')
assert singles.groupby('family').wrong_high.sum().to_dict()=={'BERT':549,'Decision':37}
assert all(singles.query("family=='Decision'").set_index('rep').nll<singles.query("family=='BERT'").set_index('rep').nll)
assert all(singles.query("family=='Decision'").set_index('rep').auc<singles.query("family=='BERT'").set_index('rep').auc)
singles.to_csv(s8,index=False)
singles.query("family=='Decision'").drop(columns=['wrong_low','wrong_high','sure','nll_cal']).to_csv(single_path,index=False)

second=t/'Table_4_second_level.csv'
s9=t/'Table_S9_PU_reference.csv'
stage2=pd.read_csv(second,float_precision='round_trip')
if 'PU raw' in stage2.model.values:
    references=['PU raw','PU published calibration']
    stage2[stage2.model.isin(references)].to_csv(s9,index=False)
    stage2[~stage2.model.isin(references)].to_csv(second,index=False)
assert set(pd.read_csv(second,float_precision='round_trip').model)==set(models)
assert set(pd.read_csv(s9).model)=={'PU raw','PU published calibration'}

bag=t/'Table_S4_PU_30_bag_metrics.csv'
bag_results=pd.read_csv(bag,float_precision='round_trip')
if 'nll' in bag_results:
    bag_results.to_csv(d/'28_pu_bag_raw_metrics_audit.csv',index=False)
    bag_results.drop(columns=['nll']).to_csv(bag,index=False)
source_metrics=t/'Table_S6_source_stratification.csv'
source_results=pd.read_csv(source_metrics,float_precision='round_trip')
if source_results.model.isin(references := ['PU raw','PU published calibration']).any():
    source_results.to_csv(d/'29_source_stratification_all_versions_audit.csv',index=False)
    source_results[~source_results.model.isin(references)].to_csv(source_metrics,index=False)
(root/'qa').mkdir(exist_ok=True)
matrices=pd.read_csv(second).set_index('model').loc[['Text fusion','PU calibrated','Final fusion'],
                                                      ['n','tn','fp','fn','tp']].reset_index()
matrices.insert(1,'figure',['Fig. 3a','Fig. 4a','Fig. 4c'])
matrices.insert(2,'classification_threshold',0.5)
assert (matrices[['tn','fp','fn','tp']].sum(axis=1)==matrices.n).all()
matrices.to_csv(t/'Table_S10_main_confusion_matrices.csv',index=False)

cert=[]
for r in sorted(t.glob('Table_*.csv')):
    with r.open(encoding='utf-8',newline='') as f:
        reader=csv.reader(f); fields=next(reader)
        cert.append(dict(name=r.stem,rows=[fields]+[[value if value else None for value in row] for row in reader]))
(root/'qa'/'workbook_input.json').write_text(json.dumps(cert,ensure_ascii=False),encoding='utf-8')
