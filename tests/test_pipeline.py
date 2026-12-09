"""Regression tests for the published Wine Quality training pipeline."""
import unittest
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from src.model import load_data, train_models, LABELS


class WinePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=load_data()
        (cls.models,cls.metrics,cls.X_train,cls.X_test,
         cls.y_train,cls.y_test)=train_models()

    def test_data_quality(self):
        self.assertEqual(len(self.df),1359)
        self.assertEqual(len(self.df.columns),12)
        self.assertFalse(self.df.duplicated().any())
        self.assertEqual(int(self.df.isna().sum().sum()),0)

    def test_split_disjoint_and_complete(self):
        self.assertEqual(len(self.X_train)+len(self.X_test),len(self.df))
        self.assertTrue(set(self.X_train.index).isdisjoint(set(self.X_test.index)))
        self.assertEqual(len(self.X_train.columns),11)

    def test_probability_consistency(self):
        for name,model in self.models.items():
            with self.subTest(model=name):
                p=model.predict_proba(self.X_test.head(20))
                self.assertEqual(p.shape,(20,len(LABELS)))
                np.testing.assert_allclose(p.sum(axis=1),np.ones(20),rtol=1e-8,atol=1e-8)
                self.assertTrue(np.isfinite(p).all())

    def test_holdout_metrics_consistent(self):
        for name,model in self.models.items():
            with self.subTest(model=name):
                row=self.metrics.set_index("Model").loc[name]
                predictions=model.predict(self.X_test)
                self.assertAlmostEqual(row["Accuracy"],accuracy_score(self.y_test,predictions))
                self.assertAlmostEqual(row["Macro F1"],f1_score(self.y_test,predictions,average="macro"))
