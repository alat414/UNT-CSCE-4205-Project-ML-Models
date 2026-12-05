import unittest
import pandas as pd
from pathlib import Path
import sys

# 1. Path setup
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
train_dir = project_root / "train"
sys.path.append(str(train_dir))

# 2. Import the ORIGINAL function from svm_rbf.py
from svm_rbf import load_data as load_raw_svm_data

class TestSVMUnit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.train_folder = project_root / "train"
        cls.test_folder = project_root / "test"
        
        cls.feature_names = [f"feature_{i}" for i in range(561)]
        cls.label_map = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 
                         4: "SITTING", 5: "STANDING", 6: "LAYING"}
        
        # 3. CREATE THE WRAPPER HERE
        # We call the raw function, get the arrays, and convert to a DataFrame
        def get_df_for_test(folder_path):
            split_name = folder_path.name # "train" or "test"
            X, y, subject = load_raw_svm_data(split_name)
            
            XData = pd.DataFrame(X, columns=cls.feature_names)
            yLabels = pd.Series(y).map(cls.label_map).to_numpy()
            meta = pd.DataFrame({"Subject": subject, "Activity": yLabels})
            return pd.concat([XData, meta], axis=1)

        # 4. Use our local wrapper to load the data
        cls.train_df = get_df_for_test(cls.train_folder)
        cls.test_df = get_df_for_test(cls.test_folder)

    def test_01_dataframe_dimensions(self):
        self.assertEqual(self.train_df.shape[0], 7352)
        self.assertEqual(self.train_df.shape[1], 563)
        self.assertEqual(self.test_df.shape[0], 2947)
        self.assertEqual(self.test_df.shape[1], 563)

    def test_02_no_missing_values(self):
        self.assertEqual(self.train_df.isna().sum().sum(), 0)
        self.assertEqual(self.test_df.isna().sum().sum(), 0)

    def test_03_label_mapping_accuracy(self):
        valid_activities = set(self.label_map.values())
        loaded_train_activities = set(self.train_df['Activity'].unique())
        self.assertTrue(loaded_train_activities.issubset(valid_activities))
        self.assertNotIn(1, loaded_train_activities)

    def test_04_feature_columns_integrity(self):
        self.assertEqual(list(self.train_df.columns[:561]), self.feature_names)
        self.assertEqual(list(self.train_df.columns[-2:]), ['Subject', 'Activity'])

if __name__ == '__main__':
    unittest.main()