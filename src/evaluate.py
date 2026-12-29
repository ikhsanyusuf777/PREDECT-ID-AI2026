"""Review-level paired bootstrap, audits and error diagnostics."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from .data import OUT, LABELS, SEEDS, TEXT, load_raw, clean, split

METHODS=['NB','LR','P1','LEM','NB_uni']
CONTRASTS=[('P1','NB'),('LEM','NB'),('P1','LEM'),('P1','LR')]
B=10000
BOOT_SEED=202612
SLANG=r'\b(?:gak|ga|ngga|nggak|gk|tdk|bgt|banget|yg|dgn|bkn|udah|udh|blm|jgn|sm|gitu|brg|dr|aja|trus)\b'

def validate(p,d,methods):
    assert not p.duplicated(['task','method','seed','row_id']).any()
    assert set(p.method)==set(methods) and set(p.task)==set(LABELS)
    assert set(p.seed)==set(SEEDS)
    for seed in SEEDS:
        test=d.iloc[split(d,seed)[2]].set_index('row_id').sort_index()
        for task,labels in LABELS.items():
            for m in methods:
                x=p[(p.task==task)&(p.method==m)&(p.seed==seed)].set_index('row_id').sort_index()
                assert x.index.equals(test.index) and x.actual.equals(test[task])
                assert set(x.predicted)<=set(labels)

def slices(d,te,tr):
    t=d.iloc[te]
    r=t['Customer Rating']
    neg=t.Sentiment.eq('Negative')
    seen=t['Product Name'].isin(d['Product Name'].iloc[tr])
    return {'short':t[TEXT].str.split().str.len().le(5),
            'informal':t[TEXT].str.contains(SLANG,regex=True),
            'rating_conflict':(neg & r.ge(4)) | (~neg & r.le(2)),
            'anger':t.Emotion.eq('Anger'),'product_seen':seen}

def scores(p,d):
    rows=[]; classes=[]; cms=[]; flags=[]; within=[]
    for (task,method,seed),a in p.groupby(['task','method','seed']):
        labs=LABELS[task]
        tr,_,te=split(d,seed)
        a=a.set_index('row_id').loc[d.row_id.iloc[te]]
        key=dict(task=task,method=method,seed=seed)
        y,z=a.actual.to_numpy(),a.predicted.to_numpy()
        v=f1_score(y,z,labels=labs,average=None,zero_division=0)
        rows.append(dict(**key,macro_f1=v.mean(),accuracy=accuracy_score(y,z)))
        c=confusion_matrix(y,z,labels=labs)
        for i,l in enumerate(labs):
            classes.append(dict(**key,label=l,support=int(c[i].sum()),f1=v[i]))
            for j,b in enumerate(labs):
                cms.append(dict(**key,actual=l,predicted=b,n=int(c[i,j])))
        err=y!=z
        if task=='Emotion':
            same=np.isin(y,['Love','Happy'])==np.isin(z,['Love','Happy'])
            within.append(dict(**key,errors=err.sum(),same_polarity=(same&err).sum(),
                               opposite_polarity=(~same&err).sum()))
        for k,mask in slices(d,te,tr).items():
            for present in (True,False):
                idx=mask.to_numpy()==present
                n=int(idx.sum()); e=int(err[idx].sum())
                flags.append(dict(**key,group=k,present=present,n=n,errors=e,error_rate=e/n if n else np.nan))
    runs=pd.DataFrame(rows)
    means=runs.groupby(['task','method'])[['macro_f1','accuracy']].agg(['mean','std'])
    means.columns=['_'.join(c) for c in means.columns]
    means.reset_index().to_csv(OUT/'summary.csv',index=False)
    for name,table in [('metrics',runs),('per_class',classes),('confusion',cms),
                       ('error_groups',flags),('polarity_errors',within)]:
        pd.DataFrame(table).to_csv(OUT/(name+'.csv'),index=False)
    print(means.to_string(),flush=True)

def batch_f1(codes,k,idx):
    """Compute macro-F1 for a batch of bootstrap resamples with a fixed class list."""
    offsets=np.arange(len(idx))[:,None]*(k*k)
    cm=np.bincount((codes[idx]+offsets).ravel(),minlength=len(idx)*k*k).reshape(-1,k,k)
    den=cm.sum(1)+cm.sum(2)
    return (2*cm.diagonal(axis1=1,axis2=2)/np.maximum(den,1)).mean(1)

def bootstrap(p,reps=B):
    # The same review indices are used jointly over models, seeds and tasks.
    rows=[]
    for task,labs in LABELS.items():
        rng=np.random.default_rng(BOOT_SEED)
        a=p[p.task==task]
        y=a.drop_duplicates('row_id').set_index('row_id').actual.sort_index()
        ids={v:i for i,v in enumerate(labs)}
        k=len(labs)
        codes={}
        for m in ('NB','P1','LEM','LR'):
            pred=a[a.method==m].pivot(index='row_id',columns='seed',values='predicted').loc[y.index,SEEDS]
            codes[m]=[k*y.map(ids).to_numpy()+pred[s].map(ids).to_numpy() for s in SEEDS]
        vals={m:[] for m in codes}
        for b in range(0,reps,128):
            idx=rng.integers(len(y),size=(min(128,reps-b),len(y)))
            if b==0:
                idx=np.vstack([np.arange(len(y)),idx])
            for m in codes:
                vals[m].append(np.mean([batch_f1(c,k,idx) for c in codes[m]],axis=0))
        for left,right in CONTRASTS:
            delta=np.concatenate(vals[left])-np.concatenate(vals[right])
            obs=delta[0]; boot=delta[1:]
            # Two-sided centered bootstrap test with a Monte Carlo correction.
            prob=(1+np.sum(np.abs(boot-obs)>=abs(obs)))/(reps+1)
            lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(task=task,left=left,right=right,delta=obs,low95=lo,high95=hi,
                             p_raw=prob,p_bonferroni=min(1.,prob*len(CONTRASTS)*len(LABELS)),
                             replicates=reps,seed=BOOT_SEED))
    return pd.DataFrame(rows)

def evaluate():
    d,_=clean(load_raw())
    p=pd.concat([pd.read_csv(OUT/('pred_'+name+'.csv')) for name in ['baseline','P1','LEM']],ignore_index=True)
    validate(p,d,METHODS)
    scores(p,d)
    b=bootstrap(p)
    print(b.to_string(index=False))
    b.to_csv(OUT/'paired_bootstrap.csv',index=False)
    from .plots import draw
    draw()

if __name__=='__main__':
    evaluate()
