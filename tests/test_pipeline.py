import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from src.data import load_raw,clean,split,SEEDS,OUT,TEXT,LABELS
from src.baseline import chosen
from src.evaluate import validate,METHODS,batch_f1,bootstrap

class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,cls.audit=clean(load_raw())

    def test_exclusions(self):
        self.assertEqual(self.audit['conflict_groups'],27)
        self.assertEqual(self.audit['conflict_rows'],57)
        self.assertEqual(self.audit['redundant_rows'],82)
        self.assertEqual(len(self.d),5261)
        self.assertTrue(self.d[TEXT].is_unique)
        self.assertEqual(self.d.Category.nunique(),29)

    def test_conflicting_duplicates(self):
        # Synthetic rows are used exclusively for unit testing.
        x=pd.DataFrame({TEXT:['  Ａ   Z','a z','B','b','C'],
                        'Emotion':['Love','Happy','Fear','Fear','Anger'],
                        'Sentiment':['Positive','Positive','Negative','Negative','Negative']})
        self.assertEqual(clean(x)[0].row_id.tolist(),[2,4])

    def test_split_and_shared_holdout(self):
        d=self.d; original=None; previous=None
        for seed in SEEDS:
            tr,va,te=split(d,seed)
            self.assertEqual([len(tr),len(va),len(te)],[3682,789,790])
            if original is None:
                original=te
            np.testing.assert_array_equal(original,te)
            if previous is not None:
                self.assertFalse(np.array_equal(previous,tr))
            previous=tr
            sets=[set(d[TEXT].iloc[idx]) for idx in [tr,va,te]]
            for i,j in ((0,1),(0,2),(1,2)):
                self.assertTrue(sets[i].isdisjoint(sets[j]))
            for label in LABELS:
                for idx in [tr,va,te]:
                    prop=d.iloc[idx][label].value_counts(normalize=True)
                    self.assertLess((prop-d[label].value_counts(normalize=True)).abs().max(),0.002)
        self.assertEqual(chosen([.6,.7,.7]),1)

    def test_bootstrap_implementation(self):
        y=np.array([0,0,1,1,2,2])
        z=np.array([0,1,1,1,2,1])
        ix=np.array([[0,1,2,3,4,5],[0,0,1,1,2,3],[2,2,2,3,3,3]])
        expected=[f1_score(y[i],z[i],labels=[0,1,2],average='macro',zero_division=0) for i in ix]
        np.testing.assert_allclose(batch_f1(y*3+z,3,ix),expected,rtol=1e-12)

class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,_=clean(load_raw())
        cls.p=pd.concat([pd.read_csv(OUT/f'pred_{s}.csv') for s in ['baseline','P1','LEM']])
        cls.runs=pd.read_csv(OUT/'metrics.csv')

    def test_full_coverage(self):
        validate(self.p,self.d,METHODS)
        self.assertEqual(len(self.p),23700)
        self.assertEqual(len(self.runs),30)

   
    def test_choices_validation(self):
        for name in ['baseline', 'P1', 'LEM']:
            a = pd.read_csv(OUT/f'validation_{name}.csv')
            for keys, g in a.groupby(['task', 'method', 'seed']):
                self.assertEqual(len(g), 8 if name == 'baseline' else 12)
                self.assertEqual(g.selected.sum(), 1)
                self.assertEqual(g[g.selected].index[0], g.validation_f1.idxmax())
                if name != 'baseline':
                    self.assertEqual(g.trainable.nunique(), 1)
                    self.assertEqual(g.trainable.iloc[0], 70661 if keys[0] == 'Emotion' else 66050)

    def test_metrics_and_counts(self):
        a=pd.read_csv(OUT/'summary.csv').set_index(['task','method'])
        b=pd.read_csv(OUT/'confusion.csv')
        for (t,m),r in self.runs.groupby(['task','method']):
            for metric in ['macro_f1','accuracy']:
                self.assertAlmostEqual(a.loc[t,m][metric+'_mean'],r[metric].mean(),places=12)
                self.assertAlmostEqual(a.loc[t,m][metric+'_std'],r[metric].std(ddof=1),places=12)
            for row in r.itertuples():
                s=row.seed
                pred=self.p.query('seed==@s & method==@m & task==@t')
                expected=f1_score(pred.actual,pred.predicted,average='macro')
                self.assertAlmostEqual(row.macro_f1,expected,places=12)
                self.assertAlmostEqual(row.accuracy,accuracy_score(pred.actual,pred.predicted),places=12)
                cm=b.query('seed==@s & method==@m & task==@t').pivot(index='actual',columns='predicted',values='n')
                np.testing.assert_array_equal(cm.loc[LABELS[t],LABELS[t]].to_numpy(),confusion_matrix(pred.actual,pred.predicted,labels=LABELS[t]))

    def test_paired_effects(self):
        b=pd.read_csv(OUT/'paired_bootstrap.csv')
        a=pd.read_csv(OUT/'summary.csv').set_index(['task','method'])
        self.assertEqual(len(b),8)
        for v in b.itertuples():
            self.assertEqual(v.replicates,10000)
            self.assertAlmostEqual(v.delta,a.loc[v.task,v.left].macro_f1_mean-a.loc[v.task,v.right].macro_f1_mean,places=12)
            self.assertAlmostEqual(v.p_bonferroni,min(1,v.p_raw*8))
        same=self.p.copy()
        same['predicted']=same.actual
        test=bootstrap(same,reps=12)
        self.assertTrue((test.p_raw==1).all())
        self.assertTrue((test.delta==0).all())

if __name__=='__main__':
    unittest.main()
