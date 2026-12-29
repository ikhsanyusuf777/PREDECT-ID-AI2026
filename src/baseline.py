"""Baselines: TF-IDF is fitted on training text only."""
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from .data import SEEDS,OUT,LABELS,TEXT,load_raw,clean,split

GRIDS = {
    'NB': [0.001, 0.005, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0],
    'LR': [0.1, 0.5, 1.0, 4.0, 10.0, 20.0, 50.0, 100.0],
    'NB_uni': [0.001, 0.005, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
}

def chosen(values):
    # In case of a tie the first candidate is selected.
    return int(np.argmax(values))

def prediction(d,test,task,seed,method,pred):
    return pd.DataFrame(dict(row_id=d.row_id.iloc[test].to_numpy(),task=task,seed=seed,
                             method=method,actual=d[task].iloc[test].to_numpy(),predicted=pred))

def fit(d):
    preds,log=[],[]
    for seed in SEEDS:
        tr,va,te=split(d,seed)
        for high in (1,2):
            vec=TfidfVectorizer(ngram_range=(1,high),lowercase=False,token_pattern=r'(?u)\b\w+\b',
                                sublinear_tf=True,min_df=1,smooth_idf=True,norm='l2')
            train=vec.fit_transform(d[TEXT].iloc[tr])
            valid=vec.transform(d[TEXT].iloc[va])
            for task,labels in LABELS.items():
                y=d[task].to_numpy()
                for name in (['NB_uni'] if high==1 else ['NB','LR']):
                    runs=[]; scores=[]
                    for param in GRIDS[name]:
                        start=perf_counter()
                        model=LogisticRegression(C=param,solver='lbfgs',max_iter=1000,random_state=seed) if name=='LR' else MultinomialNB(alpha=param)
                        model.fit(train,y[tr])
                        score=f1_score(y[va],model.predict(valid),labels=labels,average='macro',zero_division=0)
                        runs.append(model); scores.append(score)
                        log.append(dict(method=name,task=task,seed=seed,features=train.shape[1],
                                        parameter=param,validation_f1=score,selected=False,seconds=perf_counter()-start))
                    pos=chosen(scores)
                    log[-len(scores)+pos]['selected']=True
                    pred=runs[pos].predict(vec.transform(d[TEXT].iloc[te]))
                    preds.append(prediction(d,te,task,seed,name,pred))
                    print(name,task,seed,'validation',round(scores[pos],4),flush=True)
    pd.concat(preds).to_csv(OUT/'pred_baseline.csv',index=False)
    pd.DataFrame(log).to_csv(OUT/'validation_baseline.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        fit(clean(load_raw())[0])
