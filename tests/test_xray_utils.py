import unittest

import numpy as np

import xray_utils as xu


class SplitTest(unittest.TestCase):
    def test_keeps_class_balance_and_no_overlap(self):
        y = np.array([1] * 26 + [0] * 74)
        train, test = xu.stratified_split(y, test_size=0.2, seed=0)
        self.assertEqual(len(set(train) & set(test)), 0)
        self.assertEqual(len(train) + len(test), 100)
        self.assertEqual(int(y[test].sum()), 5)   # 20% of 26, rounded
        self.assertEqual(int((y[test] == 0).sum()), 15)

    def test_same_seed_same_split(self):
        y = np.array([0, 1] * 20)
        a = xu.stratified_split(y, 0.25, seed=3)
        b = xu.stratified_split(y, 0.25, seed=3)
        np.testing.assert_array_equal(a[1], b[1])


class WeightTest(unittest.TestCase):
    def test_rare_class_gets_more_weight(self):
        w = xu.class_weights([0] * 75 + [1] * 25)
        self.assertAlmostEqual(w[0], 100 / (2 * 75))
        self.assertAlmostEqual(w[1], 2.0)


class ReportTest(unittest.TestCase):
    def test_metrics(self):
        y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
        y_prob = [0.9, 0.8, 0.4, 0.3, 0.1, 0.2, 0.6, 0.1, 0.1, 0.2]
        r = xu.binary_report(y_true, y_prob)
        self.assertEqual((r["tp"], r["fn"], r["fp"], r["tn"]), (2, 2, 1, 5))
        self.assertAlmostEqual(r["recall_covid"], 0.5)
        self.assertAlmostEqual(r["accuracy"], 0.7)
        self.assertAlmostEqual(r["baseline_accuracy"], 0.6)

    def test_no_positive_predictions(self):
        r = xu.binary_report([1, 0], [0.1, 0.1])
        self.assertEqual(r["precision_covid"], 0.0)
        self.assertEqual(r["f1_covid"], 0.0)


if __name__ == "__main__":
    unittest.main()
