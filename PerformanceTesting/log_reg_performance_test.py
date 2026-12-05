import unittest
import pandas as pd
from pathlib import Path
import sys
import time
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
train_dir = project_root / "train"
sys.path.append(str(train_dir))

from datasets_log_reg import load_data

class TestLogRegPerformance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.train_folder = project_root / "train"
        cls.test_folder = project_root / "test"
        
        cls.feature_names = [f"feature_{i}" for i in range(561)]
        cls.label_map = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 
                         4: "SITTING", 5: "STANDING", 6: "LAYING"}
        
        train_df = load_data(cls.train_folder, cls.feature_names, cls.label_map)
        test_df = load_data(cls.test_folder, cls.feature_names, cls.label_map)
        
        cls.X_train = train_df.iloc[:, :561]
        cls.y_train = train_df['Activity']
        cls.X_test = test_df.iloc[:, :561]
        cls.y_test = test_df['Activity']
        
        cls.scaler = StandardScaler()
        cls.X_train_scaled = cls.scaler.fit_transform(cls.X_train)
        cls.X_test_scaled = cls.scaler.transform(cls.X_test)
        
        # Train Model
        cls.model = LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42)
        cls.model.fit(cls.X_train_scaled, cls.y_train)
        
        # Get Predictions
        cls.y_pred = cls.model.predict(cls.X_test_scaled)

    def test_01_accuracy_threshold(self):
        """Sanity: Ensure model accuracy is at least 94%."""
        acc = accuracy_score(self.y_test, self.y_pred)
        self.assertGreater(acc, 0.94, f"Accuracy dropped to {acc:.4f}!")

    def test_02_no_weird_predictions(self):
        """Sanity: Ensure the model outputs valid activity names."""
        unique_preds = set(self.y_pred)
        valid_activities = set(self.label_map.values())
        self.assertTrue(unique_preds.issubset(valid_activities))

    def test_03_prediction_speed_is_ultra_fast(self):
        """Performance: Ensure linear model prediction takes < 0.1 seconds."""
        start = time.perf_counter()
        self.model.predict(self.X_test_scaled)
        duration = time.perf_counter() - start
        
        # LogReg should predict in milliseconds, definitely under 0.1s
        self.assertLess(duration, 0.1, f"Prediction took {duration:.4f}s, expected < 0.1s.")

if __name__ == '__main__':
    unittest.main()