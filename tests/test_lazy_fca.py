import unittest

import numpy as np

from src.lazy_fca import (
    calculate_candidate_metrics,
    get_covered_objects,
    interval_meet,
    load_breast_cancer_data,
    prepare_fca_fold,
    predict_fca_fast,
)


class LazyFCATests(unittest.TestCase):
    def test_interval_meet_contains_both_objects(self):
        first = np.array([1.0, 5.0, 2.0])
        second = np.array([3.0, 2.0, 2.0])
        lower, upper = interval_meet(first, second)
        self.assertTrue(np.all(lower <= first))
        self.assertTrue(np.all(lower <= second))
        self.assertTrue(np.all(upper >= first))
        self.assertTrue(np.all(upper >= second))

    def test_coverage_checks_every_feature(self):
        X = np.array([[1.0, 2.0], [1.5, 2.5], [2.5, 2.5]])
        covered = get_covered_objects(X, np.array([1.0, 2.0]), np.array([2.0, 3.0]))
        np.testing.assert_array_equal(covered, np.array([True, True, False]))

    def test_candidate_metrics(self):
        metrics = calculate_candidate_metrics(
            supporters=8,
            opposers=2,
            class_count=20,
            reference_count=50,
        )
        self.assertAlmostEqual(metrics["precision"], 0.8)
        self.assertAlmostEqual(metrics["support"], 0.4)
        self.assertAlmostEqual(metrics["lift"], 2.0)

    def test_fold_preparation_and_prediction(self):
        X, y = load_breast_cancer_data()
        fold_data = prepare_fca_fold(X.iloc[:80], y.iloc[:80], group_size=5)
        predictions = predict_fca_fast(X.iloc[80].to_numpy(), fold_data)
        self.assertEqual(set(predictions), {1, 3, 5, 10})
        self.assertTrue(all(value in (0, 1) for value in predictions.values()))


if __name__ == "__main__":
    unittest.main()
