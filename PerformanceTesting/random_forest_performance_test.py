import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score

# Paths
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
train_dir = project_root / "train"
sys.path.append(str(train_dir))

from datasets_rf import load_data

class TestRandomForestPerformance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Runs ONCE to load data and train the model."""
        cls.train_folder = project_root / "train"
        cls.test_folder = project_root / "test"
        
        cls.feature_names = [f"feature_{i}" for i in range(561)]
        cls.label_map = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 
                         4: "SITTING", 5: "STANDING", 6: "LAYING"}
        
        # Load Data
        train_df = load_data(cls.train_folder, cls.feature_names, cls.label_map)
        test_df = load_data(cls.test_folder, cls.feature_names, cls.label_map)
        
        cls.X_train = train_df.iloc[:, :561]
        cls.y_train = train_df['Activity']
        cls.X_test = test_df.iloc[:, :561]
        cls.y_test = test_df['Activity']
        
        # Preprocess
        cls.scaler = StandardScaler()
        cls.X_train_scaled = cls.scaler.fit_transform(cls.X_train)
        cls.X_test_scaled = cls.scaler.transform(cls.X_test)
        
        # Train Baseline Model
        cls.baseline_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        cls.baseline_rf.fit(cls.X_train_scaled, cls.y_train)
        
        # Feature Selection & Final Model
        selector = SelectFromModel(cls.baseline_rf, threshold='median', prefit=True)
        cls.X_train_selected = selector.transform(cls.X_train_scaled)
        cls.X_test_selected = selector.transform(cls.X_test_scaled)
        
        cls.final_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        cls.final_rf.fit(cls.X_train_selected, cls.y_train)
        
        # Store predictions for tests
        cls.y_pred_baseline = cls.baseline_rf.predict(cls.X_test_scaled)
        cls.y_pred_final = cls.final_rf.predict(cls.X_test_selected)

    def test_01_baseline_accuracy_threshold(self):
        """Sanity: Ensure baseline model doesn't drop below 91% accuracy."""
        acc = accuracy_score(self.y_test, self.y_pred_baseline)
        self.assertGreater(acc, 0.91, f"Baseline accuracy dropped to {acc:.4f}! Pipeline is broken.")

    def test_02_selected_model_accuracy_threshold(self):
        """Sanity: Ensure feature-selected model doesn't drop below 91% accuracy."""
        acc = accuracy_score(self.y_test, self.y_pred_final)
        self.assertGreater(acc, 0.91, f"Selected model accuracy dropped to {acc:.4f}! Pipeline is broken.")

    def test_03_feature_selection_doesnt_hurt_performance(self):
        """Sanity: Ensure pruning half the features doesn't drop accuracy by more than 2%."""
        acc_baseline = accuracy_score(self.y_test, self.y_pred_baseline)
        acc_final = accuracy_score(self.y_test, self.y_pred_final)
        
        difference = acc_baseline - acc_final
        self.assertLess(difference, 0.02, f"Feature selection hurt accuracy by {difference*100:.2f}%!")

    def test_04_no_weird_predictions(self):
        """Sanity: Ensure the model outputs valid activity names, not garbage."""
        unique_preds = set(self.y_pred_final)
        valid_activities = set(self.label_map.values())
        
        self.assertTrue(unique_preds.issubset(valid_activities), 
                        "Model predicted an invalid activity class.")

if __name__ == '__main__':
    unittest.main()
