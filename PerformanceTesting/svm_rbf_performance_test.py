import unittest
import pandas as pd
from pathlib import Path
import sys
import time

# 1. Path setup
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
train_dir = project_root / "train"
sys.path.append(str(train_dir))

# 2. Import the data loader and the model
from svm_rbf import load_data as load_raw_svm_data
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

class TestSVMPerformance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Runs ONCE to load data and train the model."""
        cls.train_folder = project_root / "train"
        cls.test_folder = project_root / "test"
        
        cls.feature_names = [f"feature_{i}" for i in range(561)]
        cls.label_map = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 
                         4: "SITTING", 5: "STANDING", 6: "LAYING"}
        
        # Helper to load raw data and convert to DataFrame
        def get_df_for_test(folder_path):
            split_name = folder_path.name
            X, y, subject = load_raw_svm_data(split_name)
            XData = pd.DataFrame(X, columns=cls.feature_names)
            yLabels = pd.Series(y).map(cls.label_map).to_numpy()
            return XData, yLabels

        # Load and scale
        cls.X_train, cls.y_train = get_df_for_test(cls.train_folder)
        cls.X_test, cls.y_test = get_df_for_test(cls.test_folder)
        
        cls.scaler = StandardScaler()
        cls.X_train_scaled = cls.scaler.fit_transform(cls.X_train)
        cls.X_test_scaled = cls.scaler.transform(cls.X_test)
        
        # Train the SVM using the best hyperparameters found during your CV grid search
        cls.model = SVC(kernel='rbf', C=100, gamma=1e-4, random_state=42)
        cls.model.fit(cls.X_train_scaled, cls.y_train)
        
        # Get Predictions
        cls.y_pred = cls.model.predict(cls.X_test_scaled)

    def test_01_accuracy_threshold(self):
        """Sanity: Ensure model accuracy is at least 94% (Focus method)."""
        acc = accuracy_score(self.y_test, self.y_pred)
        # We set the threshold at 94% because we know SVM should hit ~95%+
        self.assertGreater(acc, 0.94, f"Accuracy dropped to {acc:.4f}! The kernel might be broken.")

    def test_02_no_weird_predictions(self):
        """Sanity: Ensure the model outputs valid activity names."""
        unique_preds = set(self.y_pred)
        valid_activities = set(self.label_map.values())
        self.assertTrue(unique_preds.issubset(valid_activities), "Found invalid class prediction.")

    def test_03_support_vectors_exist(self):
        """Performance: Ensure the SVM actually learned support vectors."""
        n_sv = self.model.support_vectors_.shape[0]
        self.assertGreater(n_sv, 0, "SVM has 0 support vectors! Model failed to train.")
        print(f"\n[INFO] SVM retained {n_sv} support vectors.")

    def test_04_prediction_speed_sla(self):
        """Performance: Ensure SVM prediction takes less than 10 seconds."""
        start = time.perf_counter()
        self.model.predict(self.X_test_scaled)
        duration = time.perf_counter() - start
        
        # SVM prediction usually takes 5-8 seconds on this dataset. 
        # We set the limit at 10 to ensure it doesn't hang indefinitely.
        self.assertLess(duration, 10.0, f"Prediction took {duration:.2f}s, exceeding the 10s limit.")
        print(f"\n[INFO] SVM prediction took {duration:.2f}s for {len(self.X_test_scaled)} windows.")

if __name__ == '__main__':
    unittest.main()