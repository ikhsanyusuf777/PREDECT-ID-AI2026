"""Rekonstruksi tabel dan hitungan analisis galat, luring dengan Python standar.

Jalankan di dalam paket lengkap. Kolom aktual dan prediksi dibaca per ulasan.
Keluaran menggunakan titik desimal mengikuti CSV. Salinan hasil asli ada di docs.
"""
from collections import Counter, defaultdict
import json
from statistics import mean, stdev
from verify import OUT, records, check, verify

MODELS=['NB','LR','P1','LEM','NB_uni']
TASKS=['Emotion','Sentiment']
SEEDS=['17','42','71']

def main():
    print('Tabel IV dan selisih pada Tabel V')
    verify()
    print('\nTabel I. Distribusi label')
    audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'))
    assert audit['raw']-audit['conflict_rows']-audit['redundant_rows']==audit['retained']
    counts=defaultdict(dict)
    for r in records('distribution'):
        subset=r['subset']
        n=int(r['n'])
        assert counts[r['label']].setdefault(subset,n)==n
    for label,d in counts.items():
        assert d['clean']==sum(d[s] for s in ['train','validation','test'])
        print(label,d)

    rows=defaultdict(list)
    for file in ['pred_baseline','pred_P1','pred_LEM']:
        for r in records(file):
            rows[r['task'],r['method'],r['seed']].append(r)
    # Rekonstruksi tiap sel dari prediksi, termasuk sel bernilai nol.
    cms={k:Counter((r['actual'],r['predicted']) for r in items) for k,items in rows.items()}
    for r in records('confusion'):
        assert cms[r['task'],r['method'],r['seed']][r['actual'],r['predicted']]==int(r['n'])
    per_label=defaultdict(list)
    for r in records('per_class'):
        t,m,s,c=r['task'],r['method'],r['seed'],r['label']
        cm=cms[t,m,s]
        support=sum(n for (a,b),n in cm.items() if a==c)
        assert support==int(r['support'])==counts[c]['test']
        predicted=sum(n for (a,b),n in cm.items() if b==c)
        f=2*cm[c,c]/(support+predicted)
        check(f,r['f1'])
        per_label[t,c,m].append(f)
    print('\nTabel VI. F1 per label (rerata dan SD tiga seed)')
    for c in counts:
        t='Sentiment' if c in ['Positive','Negative'] else 'Emotion'
        values=[]
        for m in MODELS:
            f=per_label[t,c,m]
            assert len(f)==3
            values.append(f'{m} {mean(f):.3f} +/- {stdev(f):.3f}')
        print(c,' | '.join(values))

    print('\nGambar 1 dan analisis kesalahan. Total tiga seed')
    positive={'Happy','Love'}
    for m in MODELS:
        emotion=sum((cms['Emotion',m,s] for s in SEEDS),Counter())
        sentiment=sum((cms['Sentiment',m,s] for s in SEEDS),Counter())
        incorrect=sum(n for (a,b),n in emotion.items() if a!=b)
        same=sum(n for (a,b),n in emotion.items() if a!=b and (a in positive)==(b in positive))
        love=sum(n for (a,b),n in emotion.items() if a=='Love')
        if m!='NB_uni':
            original=[r for r in records('polarity_errors') if r['method']==m]
            assert sum(int(r['errors']) for r in original)==incorrect
            assert sum(int(r['same_polarity']) for r in original)==same
        print(f'{m}. Galat emosi {incorrect}, polaritas sama {same} ({100*same/incorrect:.1f}%), '
              f'lintas polaritas {incorrect-same}. Love ke Happy {emotion["Love","Happy"]}/{love}.')
        print('  Galat sentimen positif ke negatif',sentiment['Positive','Negative'],
              'dan negatif ke positif',sentiment['Negative','Positive'])
    print('Contoh P1. Indeks asli berbasis nol, tanpa menyalin teks.')
    for i in ['329','849']:
        for s in SEEDS:
            r,=[r for r in rows['Emotion','P1',s] if r['row_id']==i]
            print(i,s,r['actual'],r['predicted'])

    print('\nTabel VII. Galat emosi gabungan, pembilang dan penyebut')
    groups=defaultdict(list)
    for r in records('error_groups'):
        if r['task']=='Emotion' and r['method'] in MODELS[:4]:
            groups[r['group'],r['present'],r['method']].append(r)
    for (group,present,m),rr in sorted(groups.items()):
        assert len(rr)==3
        n=sum(int(r['n']) for r in rr)
        e=sum(int(r['errors']) for r in rr)
        for r in rr:
            check(int(r['errors'])/int(r['n']),r['error_rate'])
        print(group,present,m,f'n rata-rata {n/3:.1f}, {e}/{n} = {100*e/n:.1f}%')
    print('\nCatatan. Keanggotaan subkelompok bersumber dari error_groups.csv.')
    print('Untuk membentuk ulang kelompok dari ulasan asli serta mengulang bootstrap, gunakan python run.py evaluate.')
if __name__=='__main__':
    main()
