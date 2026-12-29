
"""Recalculate the key results using only Python 3 and the saved predictions."""

import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'results'


def records(name):
    with open(OUT / (name + '.csv'), encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def check(actual, reported):
    if not math.isclose(actual, float(reported), abs_tol=1e-11):
        raise ValueError(f'Berbeda: {actual} dan {reported}')


def verify():
    by_model = defaultdict(dict)
    rows = set()
    gold = {}

    for row in records('splits'):
        if row['subset'] == 'test':
            rows.add(int(row['row_id']))

    assert len(rows) == 790

    for file in ['pred_baseline', 'pred_P1', 'pred_LEM']:
        for r in records(file):
            i, t, m, s = int(r['row_id']), r['task'], r['method'], r['seed']
            a, b = r['actual'], r['predicted']

            assert gold.setdefault((t, i), a) == a
            assert i not in by_model[t, m, s]

            by_model[t, m, s][i] = (a, b)

    assert len(by_model) == 30

    measured = defaultdict(list)

    for (t, m, s), data in by_model.items():
        assert set(data) == rows

        counts = Counter(data.values())
        labels = set(y for y, z in counts)

        assert len(labels) == (5 if t == 'Emotion' else 2)

        values = []

        for c in labels:
            tp = counts[c, c]
            denom = sum(
                n * ((y == c) + (z == c))
                for (y, z), n in counts.items()
            )

            values.append(2 * tp / denom)

        measured[t, m].append((
            statistics.mean(values),
            sum(counts[c, c] for c in labels) / len(rows)
        ))

    av = {}

    for r in records('summary'):
        t, m = r['task'], r['method']
        x = measured[t, m]

        assert len(x) == 3

        for idx, key in enumerate(['macro_f1', 'accuracy']):
            v = [e[idx] for e in x]

            check(statistics.mean(v), r[key + '_mean'])
            check(statistics.stdev(v), r[key + '_std'])

        av[t, m] = float(r['macro_f1_mean'])

        print(
            f"{t:10} {m:7} "
            f"macro-F1 {av[t, m]:.4f} "
            f"SD {float(r['macro_f1_std']):.4f} "
            f"akurasi {float(r['accuracy_mean']):.4f}"
        )

    assert len(av) == 10

    tests = list(records('paired_bootstrap'))

    assert len(tests) == 8

    for r in tests:
        t = r['task']

        check(
            av[t, r['left']] - av[t, r['right']],
            r['delta']
        )

        check(
            min(1, 8 * float(r['p_raw'])),
            r['p_bonferroni']
        )

    print(
        'OK. 23.700 prediksi, 30 pengulangan, '
        '10 ringkasan, dan 8 selisih cocok.'
    )

    print(
        'Gunakan python run.py evaluate '
        'untuk menghitung ulang seluruh bootstrap.'
    )


if __name__ == '__main__':
    verify()
