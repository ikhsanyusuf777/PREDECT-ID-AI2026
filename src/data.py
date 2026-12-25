"""Provenance, audit dan indeks split berdasarkan isi teks."""
from pathlib import Path
from hashlib import sha256
import json, zipfile, io, urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CACHE, OUT, DATA = [ROOT/x for x in ('cache','results','data')]
for p in CACHE, OUT, DATA:
    p.mkdir(exist_ok=True)
SLUG = 'jocelyndumlao/prdect-id-indonesian-emotion-classification'
DIGEST = '1dfdde6bb169ad57aab4211ecf45a75a4111b774ab43932f6d39c349bfd92bde'
TEXT = 'Customer Review'
LABELS = {'Emotion':['Anger','Fear','Happy','Love','Sadness'],
          'Sentiment':['Negative','Positive']}
SEEDS = [17, 42, 71]
TEST_SEED = 1347

def save(obj, path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

def load_raw():
    csv, archive = DATA/'PRDECT-ID Dataset.csv', DATA/'prdect.zip'
    if csv.exists():
        payload = csv.read_bytes()
    else:
        if not archive.exists():
            url = 'https://www.kaggle.com/api/v1/datasets/download/'+SLUG
            with urllib.request.urlopen(url, timeout=120) as f:
                blob = f.read()
            if not zipfile.is_zipfile(io.BytesIO(blob)):
                raise ValueError('Unduh zip Kaggle v1 secara manual sebagai data/prdect.zip')
            archive.write_bytes(blob)
        with zipfile.ZipFile(archive) as z:
            names = [i for i in z.namelist() if i.endswith('PRDECT-ID Dataset.csv')]
            if len(names)!=1:
                raise ValueError('Periksa nama CSV pada arsip Kaggle v1.')
            payload = z.read(names[0])
    if sha256(payload).hexdigest()!=DIGEST:
        raise ValueError('SHA256 CSV berbeda dari Kaggle v1. Periksa versi atau format berkas.')
    raw = pd.read_csv(io.BytesIO(payload))
    if raw.shape!=(5400,11) or raw[[TEXT,*LABELS]].isna().any().any():
        raise ValueError('Skema dataset berubah.')
    return raw

def clean(raw):
    d=raw.copy()
    d['row_id']=d.index
    d[TEXT]=(d[TEXT].str.normalize('NFKC').str.casefold().str.replace(r'\s+',' ',regex=True).str.strip())
    if d[TEXT].eq('').any():
        raise ValueError('Teks kosong')
    conflicts=d.groupby(TEXT)[list(LABELS)].nunique().max(axis=1).gt(1)
    bad=d[TEXT].isin(conflicts[conflicts].index)
    good=d.loc[~bad].drop_duplicates(TEXT,keep='first').reset_index(drop=True)
    audit=dict(raw=len(d), normalized_unique=int(d[TEXT].nunique()),
               conflict_groups=int(conflicts.sum()), conflict_rows=int(bad.sum()),
               redundant_rows=int((~bad).sum()-len(good)), retained=len(good))
    return good,audit

def split(d,seed):
    strata=d.Emotion+'|'+d.Sentiment
    pool,test=train_test_split(np.arange(len(d)),test_size=0.15,random_state=TEST_SEED,stratify=strata)
    train,val=train_test_split(pool,test_size=round(0.15*len(d)),random_state=seed,stratify=strata.iloc[pool])
    parts=[np.sort(x) for x in [train,val,test]]
    assert np.array_equal(np.sort(np.concatenate(parts)),np.arange(len(d)))
    assert d[TEXT].is_unique
    for task,labels in LABELS.items():
        assert all(set(d[task].iloc[x])==set(labels) for x in parts)
    return parts

def audit_data():
    raw=load_raw()
    d,info=clean(raw)
    info.update(csv_sha256=DIGEST,raw_nulls=int(raw.isna().sum().sum()),
                raw_text_unique=int(raw[TEXT].nunique()), categories=int(d.Category.nunique()),
                words=d[TEXT].str.split().str.len().describe().to_dict())
    counts=[]
    def describe(x,name,seed):
        for task,labels in LABELS.items():
            for label in labels:
                n=int(x[task].eq(label).sum())
                counts.append(dict(seed=seed,subset=name,task=task,label=label,n=n,total=len(x),pct=100*n/len(x)))
    describe(raw,'raw',0)
    describe(d,'clean',0)
    frames=[]
    for seed in SEEDS:
        for name,idx in zip(['train','validation','test'],split(d,seed)):
            describe(d.iloc[idx],name,seed)
            frames.append(pd.DataFrame(dict(row_id=d.row_id.iloc[idx],seed=seed,subset=name)))
    pd.concat(frames).to_csv(OUT/'splits.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'distribution.csv',index=False)
    pd.crosstab(d.Emotion,d.Sentiment).to_csv(OUT/'cross_labels.csv')
    pd.crosstab(d['Customer Rating'],d.Sentiment).to_csv(OUT/'cross_rating.csv')
    save(info,OUT/'audit.json')
    print(info)
    return d

if __name__=='__main__':
    audit_data()
