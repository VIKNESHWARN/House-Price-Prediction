import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from housing import (DEFAULT_HOME, load_data, split_data, train_model,
                     predict_price, load_or_train, save_model, evaluate)

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/housing.csv"


class HousingTests(unittest.TestCase):
    def test_clean_and_split(self):
        data, audit = load_data(DATA)
        train, test = split_data(data)
        self.assertEqual(audit["raw_rows"], 21613)
        self.assertEqual(len(train) + len(test), len(data))
        self.assertFalse(set(train["id"]) & set(test["id"]))
        self.assertTrue((data["price"] > 0).all())

    def test_prediction_and_validation(self):
        model, metrics, _ = load_or_train(DATA, BASE / "model")
        price = predict_price(model, DEFAULT_HOME)
        self.assertTrue(np.isfinite(price) and price > 0)
        self.assertGreater(metrics["r2"], 0)
        with self.assertRaises(ValueError):
            predict_price(model, dict(DEFAULT_HOME, sqft_living=-50))
        with self.assertRaises(ValueError):
            predict_price(model, dict(DEFAULT_HOME, zipcode="00000"))

    def test_metadata_version_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, audit = load_data(DATA)
            train, test = split_data(data)
            model = train_model(train)
            metrics, _ = evaluate(model, train, test, audit)
            save_model(model, metrics, tmp, DATA)
            meta_path = Path(tmp) / "model_metadata.json"
            metadata = json.loads(meta_path.read_text())
            metadata["sklearn_version"] = "0.0.0"
            meta_path.write_text(json.dumps(metadata))
            rebuilt, _, status = load_or_train(DATA, tmp)
            self.assertEqual(status, "Model trained in this runtime")
            self.assertAlmostEqual(predict_price(model, DEFAULT_HOME), predict_price(rebuilt, DEFAULT_HOME), places=5)

    def test_missing_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = pd.read_csv(DATA, dtype={"id": str, "zipcode": str}).head(4)
            data.loc[0, "bedrooms"] = np.nan
            data.loc[1, "price"] = -1
            duplicated = pd.concat([data, data.iloc[[2]]], ignore_index=True)
            path = Path(tmp) / "data.csv"
            duplicated.to_csv(path, index=False)
            cleaned, audit = load_data(path)
            self.assertEqual(audit["duplicate_rows_removed"], 1)
            self.assertEqual(audit["invalid_rows_removed"], 1)
            self.assertEqual(audit["remaining_missing_feature_cells"], 1)


if __name__ == "__main__":
    unittest.main()
