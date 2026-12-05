import unittest
import pandas as pd
from pathlib import Path
import sys

# Path resolution
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
train_dir = project_root / "train"
sys.path.append(str(train_dir))

# Import from your LogReg file
from datasets_log_reg import load_data

class TestLogRegUnit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Setup runs ONCE before all tests to load data into memory."""
        cls.train_folder = project_root / "train"
        cls.test_folder = project_root / "test"
        
        cls.feature_names = [f"feature_{i}" for i in range(561)]
        cls.label_map = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 
                         4: "SITTING", 5: "STANDING", 6: "LAYING"}
        
        cls.train_df = load_data(cls.train_folder, cls.feature_names, cls.label_map)
        cls.test_df = load_data(cls.test_folder, cls.feature_names, cls.label_map)

    def test_01_dataframe_dimensions(self):
        """Test that load_data returns the correct number of rows and columns."""
        self.assertEqual(self.train_df.shape[0], 7352)
        self.assertEqual(self.train_df.shape[1], 563)
        self.assertEqual(self.test_df.shape[0], 2947)
        self.assertEqual(self.test_df.shape[1], 563)

    def test_02_no_missing_values(self):
        """Test that there are no NaN/null values after loading."""
        self.assertEqual(self.train_df.isna().sum().sum(), 0)
        self.assertEqual(self.test_df.isna().sum().sum(), 0)

    def test_03_label_mapping_accuracy(self):
        """Test that integer labels were correctly mapped to strings."""
        valid_activities = set(self.label_map.values())
        loaded_train_activities = set(self.train_df['Activity'].unique())
        
        self.assertTrue(loaded_train_activities.issubset(valid_activities))
        self.assertNotIn(1, loaded_train_activities, "Label mapping failed.")

    def test_04_feature_columns_integrity(self):
        """Test that the feature columns are named correctly and metadata is at the end."""
        self.assertEqual(list(self.train_df.columns[:561]), self.feature_names)
        self.assertEqual(list(self.train_df.columns[-2:]), ['Subject', 'Activity'])

if __name__ == '__main__':
    unittest.main()