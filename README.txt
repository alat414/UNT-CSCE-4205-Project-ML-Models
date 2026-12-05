Synopsis:
The objective of this project is to use machine learning method that can recognize the activity of a 
participant whose data was not used for training. 

The experiment had classified basic human physical activites using a smartphone accelerometer 
and gyroscope recordings. 

The UCI Human Activity Recognition dataset contains over 10,000 windows of data from 30 participants, 6 activity classes,
and 561 engineered features, and corresponding preprocessed sensor sequences. The represenataions of this data is shown
by tabular and sequential methods.

Gustavo Alatriste – K Nearest Neighbors, Documentation and Coding
Aerith Brieden – Random Forests, Testing
Atlas – Logarithmic Classifiers, Testing
Ngoc Yen Nhi Ha- RBF Kernel Support Vector Machine, Presentation Slides

ML Methods/Pipelines:
For this project, we will use the K Nearest Neighbors, Random Forests, Logarithmic
Classifiers, and the RBF Kernel Support Vector Machine methods to experiment on the
given datasets and related features.
Moreover, the RBF method will be our focused selection for a more in-depth study. Given
the dataset’s size and variety including over 7k recordings of human movement and over
561 engineered features extracted, the RBF Kernel SVM allows for accurate measurements
and predictions.

Focused Experimental Question:
How sensitive is the selected model to one important hyperparameter or modeling choice?

Instructions for running all methods in the correct environments:

1. Environment Setup:
Ensure you have **Python 3.10+** installed. 

1. Clone this repository to your local machine:
   ```bash
   git clone https://github.com/alat414/UNT-CSCE-4205-Project-ML-Models.git
   cd UNT-CSCE-4205-Project-ML-Models

2. Add required dependencies
Note: winreg is built into Python on Windows and does not require installation. 
If you are on Mac/Linux, you may need to modify the get_hardware_info() function in the scripts to remove the winreg import

pip install numpy pandas scikit-learn matplotlib psutil

Dataset Directory Structure:
UNT-CSCE-4205-Project-ML-Models/
│
├── UCI HAR Dataset/           <-- Root dataset folder (must be named exactly this)
   ├── activity_labels.txt
   ├── features.txt
   ├── features_info.txt
   ├── focused.py                <-- file with focused study for RBF SVM method
   ├── README.txt
   ├── UnitTesting/               <-- Unit tests
   │   ├── knn_unit_test.py
   │   ├── logreg_unit_test.py
   │   ├── rf_unit_test.py
   │   └── svm_unit_test.py
   │
   ├── IntegrationTesting/        <-- Integration tests
   │   ├── knn_integration_test.py
   │   └── ... (etc)
   │
   │── PerformanceTesting/        <-- Performance tests
   │   ├── knn_perf_test.py
   │   └── ... (etc)
   │
   ├── train/                 <-- Training data
   │   ├── X_train.txt
   │   ├── y_train.txt
   │   ├── subject_train.txt
   │   └── [Model Scripts]    <-- Put your .py files here (datasets_rf.py, datasets_svm.py, etc.)
   │   
   └── test/                  <-- Testing data
       ├── X_test.txt
       ├── y_test.txt
       └── subject_test.txt

4. Running models
 
In terminal, navigate to the train folder:
cd "UCI HAR Dataset/train"

Run script:
python datasets_knn.py
python datasets_log_reg.py
python datasets_rf.py
python svm_rbf.py
Printed will show hardware specifications, training times, macro-f1 scores, accuracies, and confusion matrix.


To run unit tests:
cd UnitTesting

python random_forest_unit_test.py
python log_reg_unit_test.py
python knn_unit_test.py
python svm_rbf_unit_test.py

To run Integration tests:
cd ../IntegrationTesting

python random_forest_integration_test.py
python log_reg_integration_test.py
python knn_integration_test.py
python svm_rbf_integration_test.py

To run Performance tests:
cd ../PerformanceTesting

python random_forest_performance_test.py
python log_reg_performance_test.py
python knn_performance_test.py
python svm_rbf_performance_test.py

To run focused study:
cd../
python focused.py

# NOTE
Scripts use psutil and winreg for CPU, RAM, and GPU specs.
If on Windows, ignore this. 

If on Mac or Linux
If you are running on macOS or Linux, the winreg module will throw an ImportError. 
You must comment out the import winreg line and the winreg.OpenKey(...) block in the script, 
as Windows registry detection is not supported on those operating systems. 
(The scripts will still run perfectly fine without this hardware printout)