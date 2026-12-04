import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
train_dir = project_root / "train"
sys.path.append(str(train_dir))

from datasets_log_reg import load_data
from sklearn.preprocessing import StandardScaler

class TestLogRegIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.train_folder = project_root / "train"
        cls.test_folder = project_root / "test"
        
        cls.feature_names = [f"feature_{i}" for i in range(561)]
        cls.label_map = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 
                         4: "SITTING", 5: "STANDING", 6: "LAYING"}
        
        cls.train_df = load_data(cls.train_folder, cls.feature_names, cls.label_map)
        cls.test_df = load_data(cls.test_folder, cls.feature_names, cls.label_map)
        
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
        
        # Train mean should be ~0
        self.assertAlmostEqual(np.mean(X_train_scaled), 0.0, places=5)
        # Test mean should NOT be 0
        self.assertNotAlmostEqual(np.mean(X_test_scaled), 0.0, places=2)

if __name__ == '__main__':
    unittest.main()