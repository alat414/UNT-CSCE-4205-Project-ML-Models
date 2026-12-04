import unittest
import pandas as pd
from pathlib import Path
import sys
import os

# Add the current directory to path so we can import from the RF script
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the specific function we want to test from your main RF script
from datasets_rf import load_data

class TestRandomForestUnit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Setup runs ONCE before all tests to load data into memory."""
        cls.currentFolder = Path(__file__).parent
        cls.mainFolder = cls.currentFolder.parent
        cls.testFolder = cls.mainFolder / "test"
        
        # Create dummy feature names and label map for the test
        # We don't need the real 561 feature names just to test the logic
        cls.feature_names = [f"feature_{i}" for i in range(561)]
        cls.label_map = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 
                         4: "SITTING", 5: "STANDING", 6: "LAYING"}
        
        # Load the real data using your function
        cls.train_df = load_data(cls.currentFolder, cls.feature_names, cls.label_map)
        cls.test_df = load_data(cls.testFolder, cls.feature_names, cls.label_map)

    def test_01_dataframe_dimensions(self):
        """Test that load_data returns the correct number of rows and columns."""
        # Training set should be 7352 rows, 561 features + Subject + Activity = 563 columns
        self.assertEqual(self.train_df.shape[0], 7352, "Training data has incorrect number of rows.")
        self.assertEqual(self.train_df.shape[1], 563, "Training data has incorrect number of columns.")
        
        # Test set should be 2947 rows, 563 columns
        self.assertEqual(self.test_df.shape[0], 2947, "Test data has incorrect number of rows.")
        self.assertEqual(self.test_df.shape[1], 563, "Test data has incorrect number of columns.")

    def test_02_no_missing_values(self):
        """Test that there are no NaN/null values after loading."""
        # isna().sum().sum() adds up all nulls across the whole dataframe
        self.assertEqual(self.train_df.isna().sum().sum(), 0, "Training data contains missing values.")
        self.assertEqual(self.test_df.isna().sum().sum(), 0, "Test data contains missing values.")

    def test_03_label_mapping_accuracy(self):
        """Test that integer labels were correctly mapped to strings."""
        valid_activities = set(self.label_map.values())
        
        # Get the unique activities in our loaded dataframe
        loaded_train_activities = set(self.train_df['Activity'].unique())
        
        # Check that every loaded activity is one of the valid string names
        self.assertTrue(loaded_train_activities.issubset(valid_activities), 
                        "Found an Activity label that doesn't exist in the label_map.")
        
        # Ensure no integers slipped through unmapped
        self.assertNotIn(1, loaded_train_activities, "Label mapping failed. Found integer 1 instead of string.")

    def test_04_feature_columns_integrity(self):
        """Test that the feature columns are named correctly and metadata is at the end."""
        # Check that the first 561 columns are our feature names
        self.assertEqual(list(self.train_df.columns[:561]), self.feature_names, 
                         "The feature column names do not match the provided feature_names list.")
        
        # Check that the last two columns are exactly 'Subject' and 'Activity'
        self.assertEqual(list(self.train_df.columns[-2:]), ['Subject', 'Activity'], 
                         "The metadata columns are missing or in the wrong position.")

if __name__ == '__main__':
    unittest.main()