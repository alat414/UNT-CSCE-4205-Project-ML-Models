import unittest
import pandas as pd
from pathlib import Path
import sys
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel

current_dir = Path(__file__).parent
project_root = current_dir.parent
train_dir = current_dir.parent / "train"
sys.path.append(str(train_dir))

# Import the specific function we want to test from your main RF script
from datasets_rf import load_data

class TestRandomForestIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Setup runs ONCE before all tests to load data into memory."""
        
        # Paths
        cls.train_folder = project_root / "train"
        cls.test_folder = project_root / "test"
        
        # Dummy metadata
        cls.feature_names = [f"feature_{i}" for i in range(561)]
        cls.label_map = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 
                         4: "SITTING", 5: "STANDING", 6: "LAYING"}
        
        # Load data
        cls.train_df = load_data(cls.train_folder, cls.feature_names, cls.label_map)
        cls.test_df = load_data(cls.test_folder, cls.feature_names, cls.label_map)
        
        # Isolate just the features for the tests
        cls.X_train = cls.train_df.iloc[:, :561]
        cls.y_train = cls.train_df['Activity']
        cls.X_test = cls.test_df.iloc[:, :561]
        cls.y_test = cls.test_df['Activity']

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
        # Test mean should NOT be exactly 0 (it has its own distribution)
        self.assertNotAlmostEqual(np.mean(X_test_scaled), 0.0, places=2)

    def test_03_feature_selection_retention(self):
        """Integration Test: Ensure SelectFromModel keeps ~281 features."""
        # Scale the data first
        X_train_scaled = StandardScaler().fit_transform(self.X_train)
        
        # Train a tiny baseline model just for this test (faster than 100 trees)
        rf_baseline = RandomForestClassifier(n_estimators=10, random_state=42)
        rf_baseline.fit(X_train_scaled, self.y_train)
        
        # Select features using the median threshold
        selector = SelectFromModel(rf_baseline, threshold='median', prefit=True)
        X_selected = selector.transform(X_train_scaled)
        
        # 561 / 2 = 280.5, so it should keep 280 or 281 features
        self.assertIn(X_selected.shape[1], [280, 281], 
                      "Feature selection did not retain the expected number of features.")

if __name__ == '__main__':
    unittest.main()