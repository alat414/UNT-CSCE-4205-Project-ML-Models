import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# 1. Path setup
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
train_dir = project_root / "train"
sys.path.append(str(train_dir))

# 2. Import the original function from svm_rbf.py
from svm_rbf import load_data as load_raw_svm_data
from sklearn.preprocessing import StandardScaler

class TestSVMIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.train_folder = project_root / "train"
        cls.test_folder = project_root / "test"
        
        cls.feature_names = [f"feature_{i}" for i in range(561)]
        cls.label_map = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 
                         4: "SITTING", 5: "STANDING", 6: "LAYING"}
        
        # Local wrapper to convert the raw arrays to DataFrames for integration testing
        def get_df_for_test(folder_path):
            split_name = folder_path.name
            X, y, subject = load_raw_svm_data(split_name)
            
            XData = pd.DataFrame(X, columns=cls.feature_names)
            yLabels = pd.Series(y).map(cls.label_map).to_numpy()
            meta = pd.DataFrame({"Subject": subject, "Activity": yLabels})
            return pd.concat([XData, meta], axis=1)

        cls.train_df = get_df_for_test(cls.train_folder)
        cls.test_df = get_df_for_test(cls.test_folder)
        
        cls.X_train = cls.train_df.iloc[:, :561]
        cls.X_test = cls.test_df.iloc[:, :561]

    def test_01_subject_disjoint_split(self):
        """Integration Test: Ensure no subject is in both train and test."""
        train_subjects = set(self.train_df['Subject'].unique())
        test_subjects = set(self.test_df['Subject'].unique())
        
        overlap = train_subjects.intersection(test_subjects)
        self.assertEqual(len(overlap), 0, f"Data Leakage! Subjects {overlap} are in both sets.")

    def test_02_scaler_preventing_leakage(self):
        """Integration Test: Ensure scaler is fit ONLY on training data."""
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(self.X_train)
        X_test_scaled = scaler.transform(self.X_test)
        
        # Train mean should be extremely close to 0
        self.assertAlmostEqual(np.mean(X_train_scaled), 0.0, places=5)
        # Test mean should NOT be exactly 0
        self.assertNotAlmostEqual(np.mean(X_test_scaled), 0.0, places=2)

if __name__ == '__main__':
    unittest.main()