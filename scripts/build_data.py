from pathlib import Path
import argparse, hashlib, json, re
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
                             confusion_matrix, f1_score)

parser = argparse.ArgumentParser()
parents = Path(__file__).resolve().parents
project = next((p for p in parents if (p / "PULearning").is_dir()), parents[1])
parser.add_argument('--source', type=Path, default=project)
parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
root, out = args.source, args.out
data, tables = out/'data', out/'tables'
for directory in [data, tables]:
    directory.mkdir(parents=True, exist_ok=True)

reps = ['composition','atom_sequences_plusplus','cif_symmetrized','zmatrix','slices','cif_p1']
rd = root/'matdecision_结果汇总'
rb = root/'BERT_结果汇总'
rp = root/'PULearning'
sources = {'solid_state_dataset_structure_mp':'P-solid_state_dataset_structure_mp',
           'Ehull_5500':'N-Ehull_5500','CSPD':'N-CSPD','phonon_structures':'N-phonon_structures'}
used = set()
def csv(path, **options):
    used.add(path)
    return pd.read_csv(path, **options)
def save(name, values, table=False):
    pd.DataFrame(values).to_csv((tables if table else data)/f'{name}.csv', index=False, encoding='utf-8')
def align(frame, base, check_labels=True):
    assert frame.id.is_unique and set(frame.id) == set(base.index)
    frame = frame.set_index('id').loc[base.index]
    if check_labels and 'label' in frame:
        np.testing.assert_array_equal(frame.label, base.label)
    if 'set' in frame:
        np.testing.assert_array_equal(frame.set, base.set)
    if 'source_dir' in frame:
        np.testing.assert_array_equal(frame.source_dir, base.source_dir)
    return frame
def poly(p):
    return logit(np.clip(p,1e-7,1-1e-7))
def loss(y,p):
    return -np.log(np.clip(np.where(y==1,p,1-p),1e-7,1-1e-7))
def proc(x,y):
    return LogisticRegression(C=1,max_iter=2000,tol=1e-10).fit(poly(x),y)
def predict(model,x):
    return model.predict_proba(poly(x))[:,1]
def bins(y,p,confidence=False):
    a = np.maximum(p,1-p) if confidence else p
    b = ((p>=.5)==y).astype(int) if confidence else y
    edges = [0.5,.6,.7,.8,.9,.95,.99,1.000001] if confidence else np.linspace(0,1.000001,11)
    rows=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        use=(a>=lo)&(a<hi)
        if use.any(): rows.append(dict(lo=lo,hi=min(hi,1),n=int(use.sum()),stated=a[use].mean(),observed=b[use].mean()))
    return rows
def metrics(y,p):
    c=p>=.5
    tn,fp,fn,tp=confusion_matrix(y,c,labels=[0,1]).ravel()
    q=bins(y,p)
    return dict(n=len(y),auc=roc_auc_score(y,p),ap=average_precision_score(y,p),nll=loss(y,p).mean(),
                brier=np.mean((p-y)**2),ece=sum(k['n']*abs(k['stated']-k['observed']) for k in q)/len(y),
                accuracy=(tp+tn)/len(y),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),tn=tn,fp=fp,fn=fn,tp=tp)
def boots(y):
    rng = np.random.default_rng(20261130)
    return rng.integers(0,len(y),size=(1500,len(y)),dtype=np.int32)
def ci(values):
    return dict(zip(['low','high'],np.percentile(values,[2.5,97.5])))
def diff(y,base,new,key,idx):
    if key=='nll':
        v=loss(y,base)-loss(y,new)
        return dict(value=v.mean(),**ci(v[idx].mean(axis=1)))
    fun={'auc':roc_auc_score,'ap':average_precision_score,'f1':lambda a,b:f1_score(a,b>=.5)}[key]
    point=fun(y,new)-fun(y,base)
    return dict(value=point,**ci([fun(y[i],new[i])-fun(y[i],base[i]) for i in idx]))
def coverage(y,p):
    order=np.argsort(-p,kind='stable')
    q=p[order]; real=y[order]; n=np.r_[np.where(np.diff(q)!=0)[0]+1,len(q)]
    tp=np.cumsum(real)[n-1]
    return pd.DataFrame(dict(threshold=q[n-1],n=n,tp=tp,fp=n-tp,coverage=n/len(y),
                             precision=tp/n,recall=tp/y.sum()))
def risk(y,p):
    return coverage(((p>=.5)==y).astype(int),np.maximum(p,1-p)).assign(risk=lambda q:1-q.precision)
def select_cut(y,p):
    eligible=coverage(y,p).query('precision >= .99')
    return None if eligible.empty else float(eligible.iloc[-1].threshold)
def op(y,p,t):
    if t is None: return dict(threshold=np.nan,n=0,tp=0,fp=0,coverage=0,precision=np.nan,recall=0)
    m=p>=t
    tp=int(y[m].sum())
    return dict(threshold=t,n=int(m.sum()),tp=tp,fp=int(m.sum())-tp,coverage=m.mean(),
                precision=y[m].mean() if m.any() else np.nan,recall=tp/y.sum())
def curves(y,p,family,rep):
    x,z,_=roc_curve(y,p)
    precision,recall,_=precision_recall_curve(y,p)
    return [pd.DataFrame(dict(family=family,rep=rep,curve='ROC',x=x,y=z)),
            pd.DataFrame(dict(family=family,rep=rep,curve='PR',x=recall,y=precision))]

base=csv(root/'dataset_划分.csv').set_index('id',verify_integrity=True)
assert base.groupby(['set','label']).size().to_dict()=={('train',0):3796,('train',1):3645,('val',0):1266,('val',1):1215,('test',0):1266,('test',1):1215}
parq=rb/'data/reps.parquet'
used.add(parq)
repdata=align(pd.read_parquet(parq,columns=['id','set','label','source_dir','formula','nsites','nelements','is_ordered','spacegroup','error']+reps),base)
structure_rows=[]
for sid,row in base.iterrows():
    loc=Path(sources[row.source_dir])/Path(row.cif_path).name
    h=hashlib.sha256((root/loc).read_bytes()).hexdigest()
    structure_rows.append(dict(id=sid,structure_file=loc.as_posix(),cif_sha256=h))
st=align(pd.DataFrame(structure_rows),base)
meta=base.join(repdata[['formula','nsites','nelements','is_ordered','spacegroup','error']]).join(st)
for rep in reps:
    meta[rep+'_available']=repdata[rep].fillna('').str.strip().ne('')
    meta[rep+'_characters']=repdata[rep].fillna('').str.len()
save('01_structures',meta.reset_index().rename(columns={'id':'sample_id'}))
dups=meta[meta.cif_sha256.duplicated(keep=False)].sort_values(['cif_sha256','set'])
save('02_exact_cif_duplicate_records',dups.reset_index())
form=meta.reset_index().groupby('formula').agg(n=('id','size'),splits=('set','nunique'))
save('03_cross_split_formula_overlap',form[form.splits>1].reset_index())
save('Table_1_dataset_split',meta.groupby(['source_dir','label','set']).size().unstack().assign(total=lambda x:x.sum(axis=1)).reset_index(),True)
k=meta.reset_index().groupby(['label','spacegroup']).size().unstack(fill_value=0).reindex(columns=range(1,231),fill_value=0)
nspace=k.stack().rename('n').reset_index()
nspace['frequency']=nspace.n/nspace.label.map(meta.label.value_counts())
save('04_spacegroups',nspace)
elem=[]
for label, sub in meta.groupby('label'):
    counts={}
    for formula in sub.formula.fillna(''):
        for name in set(re.findall(r'[A-Z][a-z]?',formula)):
            counts[name]=counts.get(name,0)+1
    elem += [dict(label=label,element=e,n=n,frequency=n/len(sub)) for e,n in sorted(counts.items())]
save('05_elements',elem)
repcoverage=[]
for split, sub in meta.groupby('set'):
    for rep in reps:
        ok=sub[rep+'_available']
        v=sub.loc[ok,rep+'_characters']
        repcoverage.append(dict(set=split,rep=rep,n=len(sub),missing=int((~ok).sum()),median_chars=v.median(),p90_chars=v.quantile(.9),max_chars=v.max()))
save('06_representation_availability',repcoverage)
dec=align(csv(rd/'results_seed0/predictions_per_structure_decision.csv'),base)
d_runs=csv(rd/'results_seed0/all_runs.csv')
b_runs=csv(rb/'results_runs_final/all_runs.csv')
save('Table_S1_training_decision_seed0',d_runs,True)
save('Table_S2_training_BERT_final',b_runs,True)
val,test=base.query("set=='val'"),base.query("set=='test'")
ev=base.loc[base.set!='train']
y,v=test.label.to_numpy(),val.label.to_numpy()
ival,itest=val.index,test.index
pred=ev[['set','label','source_dir']].copy()
bert_raw={}
bert_seed_metrics=[]
for row in b_runs.itertuples():
    if row.rep not in reps: continue
    pf=csv(rb/'runs_final'/f'{row.tag}.pred.csv')
    ref=ev.loc[ev.index.isin(pf.id)]
    pa=align(pf,ref)
    assert set(ev.index)-set(ref.index)==set(ref2 for ref2 in ev.index if not meta.at[ref2,row.rep+'_available'])
    pp=pa.loc[pa.set=='test']
    bert_seed_metrics.append(dict(rep=row.rep,seed=row.seed,**metrics(pp.label.to_numpy(),pp.prob.to_numpy())))
    if row.seed==0: bert_raw[row.rep]=pa.prob
save('Table_S3_BERT_seed_sensitivity',bert_seed_metrics,True)

pudata=align(csv(rp/'id_map.csv'),base)
pu_bags=[]; memberships=[]; bag_stats=[]
for bag in range(1,31):
    aligned={}
    for tag,ref in [('train',base.query("set=='train'")),('valid',val),('test-unlabeled',test)]:
        path=rp/'splits_30'/f'id_prop_bag_{bag}_{tag}.csv'
        m=csv(path,header=None,names=['id','bag_label'])
        assert m.id.is_unique and m.id.isin(ref.index).all()
        if tag=='train':
            assert len(m)==7290 and int(m.bag_label.sum())==3645
            assert (m.bag_label.to_numpy()==ref.loc[m.id,'label'].to_numpy()).all()
        else:
            assert set(m.id)==set(ref.index)
            assert (m.bag_label.to_numpy()==(ref.loc[m.id,'label'].to_numpy() if tag=='valid' else 0)).all()
        memberships.append(m.assign(bag=bag,split_file=tag,row_in_file=np.arange(1,len(m)+1)))
    for tag,ref in [('val',val),('test',test)]:
        f=rp/'checkpoints_30'/f'{tag}_results_bag_{bag}.csv'
        s=csv(f,header=None)
        s.columns=['id','prob'] if s.shape[1]==2 else ['id','label','prob']
        aligned[tag]=align(s,ref).prob
    bagprob=pd.concat([aligned['val'],aligned['test']]).rename(f'bag_{bag:02d}')
    pu_bags.append(bagprob)
    bag_stats.append(dict(bag=bag,**metrics(y,aligned['test'].to_numpy())))
pu_matrix=pd.concat(pu_bags,axis=1).loc[ev.index]
pu_raw=pu_matrix.mean(axis=1)
assert pu_matrix.notna().all().all()
reference=align(csv(rp/'results_30/bag30_test_predictions_calibrated.csv'),test)
np.testing.assert_allclose(pu_raw.loc[itest],reference.CLscore_raw,atol=1e-12)
save('07_pu_membership_original_order',pd.concat(memberships,ignore_index=True))
save('08_pu_per_bag_probabilities',ev[['set','label']].join(pu_matrix).reset_index())
save('Table_S4_PU_30_bag_metrics',bag_stats,True)
pred['PU raw']=pu_raw

single=[]; rawdiff=[]; all_curve=[]; risk_rows=[]; all_rel=[]; pooled=[]; model_coeff=[]
for rep in reps:
    dprob=dec.loc[ev.index,'S_d7_mt_'+rep+'_raw']
    dcal=dec.loc[ev.index,'S_d7_mt_'+rep]
    bprob=bert_raw[rep].reindex(ev.index)
    assert dprob.notna().equals(bprob.notna())
    is_cal=(dec.loc[ev.index,'partition']=='cal')&bprob.notna()
    t=minimize_scalar(lambda z:loss(ev.loc[is_cal,'label'].to_numpy(),expit(poly(bprob[is_cal])/np.exp(z))).mean(),
                      bounds=(-4,4),method='bounded')
    bcal=pd.Series(expit(poly(bprob)/np.exp(t.x)),index=ev.index)
    for family,raw,cal in [('Decision',dprob,dcal),('BERT',bprob,bcal)]:
        pred[f'{family}_{rep}_raw']=raw
        pred[f'{family}_{rep}_cal']=cal
        ids=itest[raw.loc[itest].notna()]
        yt=base.loc[ids,'label'].to_numpy()
        p=raw.loc[ids].to_numpy(); pc=cal.loc[ids].to_numpy()
        conf=np.maximum(p,1-p); wrong=(p>=.5)!=yt
        idx=boots(yt)
        m=metrics(yt,p)
        auc_ci=ci([roc_auc_score(yt[i],p[i]) for i in idx])
        nll_ci=ci(loss(yt,p)[idx].mean(axis=1))
        single.append(dict(rep=rep,family=family,**m,
                           auc_low=auc_ci['low'],auc_high=auc_ci['high'],nll_low=nll_ci['low'],nll_high=nll_ci['high'],
                           wrong_low=int((wrong&(conf<.99)).sum()),wrong_high=int((wrong&(conf>=.99)).sum()),
                           sure=int((conf>=.99).sum()),nll_cal=loss(yt,pc).mean()))
        pooled.append(pd.DataFrame(dict(id=ids,family=family,rep=rep,label=yt,raw=p)))
        all_curve+=curves(yt,p,family,rep)
        all_rel += [dict(family=family,rep=rep,**b) for b in bins(yt,p,True)]
        risk_rows.append(risk(yt,p).assign(family=family,rep=rep))
    rawdiff.append(dict(rep=rep,n=len(yt),state='Raw',
                        **diff(yt,bprob.loc[ids].to_numpy(),dprob.loc[ids].to_numpy(),'nll',idx)))
    rawdiff.append(dict(rep=rep,n=len(yt),state='Calibrated',
                        **diff(yt,bcal.loc[ids].to_numpy(),dcal.loc[ids].to_numpy(),'nll',idx)))
pool=pd.concat(pooled,ignore_index=True)
pooled_reliability=[]
for family, part in pool.groupby('family'):
    p=part.raw.to_numpy(); conf=np.maximum(p,1-p); correct=(p>=.5)==part.label.to_numpy()
    for b in bins(part.label.to_numpy(),p,True):
        bb=(conf>=b['lo'])&((conf<b['hi']) if b['hi']<1 else (conf<=1))
        gp=part.loc[bb,['id']].assign(ok=correct[bb]).groupby('id').ok.agg(['sum','size']).reindex(itest,fill_value=0)
        index=boots(y)
        num=gp['sum'].to_numpy()[index].sum(axis=1); den=gp['size'].to_numpy()[index].sum(axis=1)
        pooled_reliability.append(dict(family=family,**b,**ci(num[den>0]/den[den>0])))
save('09_single_pooled_reliability',pooled_reliability)
save('10_single_reliability_by_rep',all_rel)
save('11_single_risk_coverage',pd.concat(risk_rows,ignore_index=True))
save('12_single_roc_pr',pd.concat(all_curve,ignore_index=True))
save('13_single_BERT_minus_decision_NLL',rawdiff)
save('Table_2_single_models',single,True)
def get_features(family):
    values=pred[[f'{family}_{r}_raw' for r in reps]].copy()
    values.columns=reps
    assert values.drop(columns='slices').notna().all().all()
    pred[family+'_slices_fallback']=values.slices.isna()
    return values.assign(slices=values.slices.fillna(values.composition))
D,B=get_features('Decision'),get_features('BERT')
P=pu_raw.to_frame()
K=StratifiedKFold(n_splits=5,shuffle=True,random_state=20261130)
strata=val.source_dir.to_numpy()
calibrated_d=pred[[f'Decision_{r}_cal' for r in reps]].set_axis(reps,axis=1)
eligible=calibrated_d.loc[ival].dropna()
validation_auc={r:roc_auc_score(v,calibrated_d.loc[ival,r].fillna(calibrated_d.loc[ival,'composition'])) for r in reps}
best=max(validation_auc,key=validation_auc.get)
save('14_validation_single_model_selection',[dict(rep=r,auc=a,n=len(v),selected=r==best) for r,a in validation_auc.items()])

def xy(frame,ix):
    return frame.loc[ival[ix]].to_numpy()
def first_fit(train):
    return proc(xy(D,train),v[train]),proc(xy(P,train),v[train])
def first_predict(models, x1, x2):
    return np.column_stack([predict(models[0],x1),predict(models[1],x2)])
def stage1_oof(indices):
    values=np.empty((len(indices),2))
    for train,hold in K.split(indices,strata[indices]):
        train, test_observed=indices[train], indices[hold]
        values[hold]=first_predict(first_fit(train),xy(D,test_observed),xy(P,test_observed))
    return values
def second_fit(first,y):
    return proc(first,y),proc(first[:,:1],y)
def stage2(models,s):
    return np.column_stack([predict(models[0],s),predict(models[1],s[:,:1])])

outer=np.empty((len(v),4)); folds=np.empty(len(v),dtype=int)
for fold,(train,hold) in enumerate(K.split(ival,strata),1):
    first=first_predict(first_fit(train),xy(D,hold),xy(P,hold))
    second=second_fit(stage1_oof(train),v[train])
    outer[hold]=np.column_stack([first,stage2(second,first)])
    folds[hold]=fold
indices=np.arange(len(v))
first_models=first_fit(indices)
oof=stage1_oof(indices)
second_models=second_fit(oof,v)
first_test=first_predict(first_models,D.loc[itest].to_numpy(),P.loc[itest].to_numpy())
stack_test=np.column_stack([first_test,stage2(second_models,first_test)])
models=['Text fusion','PU calibrated','Final fusion','Text-only refit']
scores=dict(zip(models,stack_test.T))
s_oof=dict(zip(models,outer.T))
pred.loc[ival,'validation_outer_fold']=folds
for model in models:
    pred.loc[ival,model]=s_oof[model]
    pred.loc[itest,model]=scores[model]
for stage,names,reg in [('text',reps,first_models[0]),('pu',['PU raw'],first_models[1]),
                       ('final',['Text fusion','PU calibrated'],second_models[0]),('text-only',['Text fusion'],second_models[1])]:
    model_coeff.append(dict(stage=stage,variable='intercept',coef=reg.intercept_[0]))
    model_coeff.extend(dict(stage=stage,variable=name,coef=value) for name,value in zip(names,reg.coef_[0]))

best_scores=calibrated_d.loc[itest,best].fillna(calibrated_d.loc[itest,'composition']).to_numpy()
mean_scores=D.loc[itest].mean(axis=1).to_numpy()
b_fused=predict(proc(B.loc[ival].to_numpy(),v),B.loc[itest].to_numpy())
pred.loc[itest,'Best single']=best_scores
pred.loc[itest,'Equal-weight mean']=mean_scores
pred.loc[itest,'BERT fusion']=b_fused
pred.loc[itest,'PU published calibration']=reference.S_PU_cal
save('15_evaluation_predictions',pred.reset_index())
save('Table_S5_frozen_fusion_coefficients',model_coeff,True)

idx=boots(y)
all_text={'Best single':best_scores,'Equal-weight mean':mean_scores,'Text fusion':scores['Text fusion'],'BERT fusion':b_fused}
save('Table_3_text_fusion',[dict(model=n,**metrics(y,p)) for n,p in all_text.items()],True)
text_diff=[dict(base=n,metric=k,**diff(y,p,scores['Text fusion'],k,idx)) for n,p in all_text.items()
           if n in ['Best single','Equal-weight mean'] for k in ['nll','auc','ap','f1']]
save('16_text_fusion_deltas',text_diff)

voted=calibrated_d.loc[itest].assign(slices=lambda x:x.slices.fillna(x.composition))
vote=(voted>=.5).sum(axis=1)
vote_table=pd.crosstab(vote,y).reindex(range(7),fill_value=0).rename_axis('votes').reset_index()
vote_table.columns=['votes','Negative','Positive']
save('17_text_vote_histogram',vote_table)
e=(voted>=.5).to_numpy()!=y[:,None]
jj=[]
for a,first in enumerate(reps):
    for b,second in enumerate(reps):
        j=(e[:,a]&e[:,b]).sum()
        u=(e[:,a]|e[:,b]).sum()
        same=voted.iloc[:,[a,b]].corr(method='spearman').iloc[0,1]
        jj.append(dict(rep_a=first,rep_b=second,intersection=j,union=u,jaccard=j/u if u else np.nan,spearman=same))
save('18_text_error_overlap',jj)
text_correct=(scores['Text fusion']>=.5)==y
best_correct=(best_scores>=.5)==y
cor=[]
for k in [0,1]:
    for label,where in [('Corrected',~best_correct&text_correct),('New error',best_correct&~text_correct)]:
        cor.append(dict(label=k,outcome=label,n=int((where&(y==k)).sum())))
save('19_text_paired_corrections',cor)

publication={**scores,'PU raw':pu_raw.loc[itest].to_numpy(),'PU published calibration':reference.S_PU_cal.to_numpy()}
summ=[]; comparisons=[]; cal=[]; score_curves=[]; works=[]; coverages=[]
for model,p in publication.items():
    m=metrics(y,p)
    unc={'nll':ci(loss(y,p)[idx].mean(axis=1))}
    for name,func in [('auc',roc_auc_score),('ap',average_precision_score),('f1',lambda a,b:f1_score(a,b>=.5))]:
        unc[name]=ci([func(y[i],p[i]) for i in idx])
    summ.append(dict(model=model,**m,**{name+'_'+bound:x for name,st in unc.items() for bound,x in st.items()}))
    cal += [dict(model=model,**b) for b in bins(y,p)]
    score_curves+=curves(y,p,model,'')
    if model in s_oof:
        tc=select_cut(v,s_oof[model])
        value=op(y,p,tc)
        row=dict(model=model,**value,val_n=op(v,s_oof[model],tc)['n'],
                 val_precision=op(v,s_oof[model],tc)['precision'])
        for key in ['precision','recall','coverage','n']:
            if tc is not None:
                z=np.array([op(y[i],p[i],tc)[key] for i in idx])
                row.update({key+'_'+k:a for k,a in ci(z[np.isfinite(z)]).items()})
        works.append(row)
        coverages.append(coverage(y,p).assign(model=model))
for model in ['Text fusion','PU calibrated','Text-only refit']:
    for key in ['auc','ap','f1','nll']:
        comparisons.append(dict(base=model,metric=key,**diff(y,scores[model],scores['Final fusion'],key,idx)))
save('Table_4_second_level',summ,True)
save('Table_5_frozen_screening',works,True)
save('20_second_level_deltas',comparisons)
save('21_second_level_reliability',cal)
save('22_second_level_roc_pr',pd.concat(score_curves,ignore_index=True))
save('23_second_level_precision_coverage',pd.concat(coverages,ignore_index=True))
a=text_correct; b=(scores['PU calibrated']>=.5)==y; f=(scores['Final fusion']>=.5)==y
four=[]
for name,use in [('Both correct',a&b),('Text only',a&~b),('PU only',~a&b),('Both wrong',~a&~b)]:
    four.append(dict(group=name,n=int(use.sum()),final_correct=int(f[use].sum())))
save('24_second_level_paired_agreement',four)
grid=np.linspace(0,1,26)
hist=[]
for model in ['PU raw','PU calibrated']:
    p=publication[model]
    for k in [0,1]:
        n,ed=np.histogram(p[y==k],grid)
        hist.extend(dict(model=model,label=k,lo=x,hi=z,n=c,fraction=c/n.sum()) for x,z,c in zip(ed[:-1],ed[1:],n))
save('25_pu_score_distribution',hist)
layer=[]
for name in ['Ehull_5500','CSPD','phonon_structures']:
    use=(y==1)|(test.source_dir.to_numpy()==name)
    for model,p in publication.items():
        layer.append(dict(negative_source=name,model=model,**metrics(y[use],p[use])))
save('Table_S6_source_stratification',layer,True)
save('26_text_fusion_curves',pd.concat([z for name,p in all_text.items() for z in curves(y,p,name,'')],ignore_index=True))
save('27_source_manifest',[dict(path=p.relative_to(root).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(used)])
summary=dict(representations=reps,best_representation=best,split_counts=base.set.value_counts().to_dict(),
    missing_slices=meta.groupby('set')['slices_available'].apply(lambda s:int((~s).sum())).to_dict(),
    exact_duplicate_records=len(dups),cross_split_exact_cifs=int((dups.groupby('cif_sha256').set.nunique()>1).sum()),
    overlap_formula_groups=int((form.splits>1).sum()),spacegroup_unavailable=int((~meta.spacegroup.between(1,230)).sum()))
(out/'analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=True))
print(pd.DataFrame(summ)[['model','auc','ap','nll','f1']].to_string(index=False))
print(pd.DataFrame(works)[['model','threshold','n','precision','recall','coverage']].to_string(index=False))
