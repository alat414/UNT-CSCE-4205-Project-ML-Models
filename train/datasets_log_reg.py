import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay, f1_score

# load_data function 
def load_data(dataFolder, feature_names, label_map):
    XData = pd.read_csv(dataFolder / f"X_{dataFolder.name}.txt", sep=r"\s+", header=None)
    XData.columns = feature_names
    YRaw = pd.read_csv(dataFolder / f"y_{dataFolder.name}.txt", sep=r"\s+", header=None).values.ravel()
    subject = pd.read_csv(dataFolder / f"subject_{dataFolder.name}.txt", sep=r"\s+", header=None).values.ravel()
    yLabels = pd.Series(YRaw).map(label_map).to_numpy()
    meta = pd.DataFrame({"Subject": subject, "Activity": yLabels})
    return pd.concat([XData.reset_index(drop=True), meta], axis=1)

# Execute methodunde 
if __name__ == '__main__':
    # Path Setup
    currentFolder = Path(__file__).parent
    mainFolder = currentFolder.parent
    testFolder = mainFolder / "test"

    # Get Feature Names
    features = pd.read_csv(mainFolder / "features.txt", sep=r"\s+", header=None)
    feature_names = features[1].values.tolist()
    seen = {}
    unique_names = []
    for name in feature_names:
        if name in seen:
            seen[name] += 1
            unique_names.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            unique_names.append(name)

    # Get Label Mapping
    activity_labels = pd.read_csv(mainFolder / "activity_labels.txt", sep=r"\s+", header=None)
    label_to_activity = dict(zip(activity_labels.iloc[:, 0], activity_labels.iloc[:, 1]))

    # Load Data (Correctly) 
    print("Loading training data...")
    train_dataframe = load_data(currentFolder, unique_names, label_to_activity)
    print("Loading test data...")
    test_dataframe = load_data(testFolder, unique_names, label_to_activity)

    # Separate Features and Labels
    X_train = train_dataframe.drop(columns=['Subject', 'Activity'])
    y_train = train_dataframe['Activity']
    X_test = test_dataframe.drop(columns=['Subject', 'Activity'])
    y_test = test_dataframe['Activity']

    # --- Preprocessing ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- Train Logistic Regression ---
    print("\nTraining Logistic Regression...")
    start_train = time.perf_counter()
    model = LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    train_time = time.perf_counter() - start_train

    # --- Predict ---
    start_pred = time.perf_counter()
    y_pred = model.predict(X_test_scaled)
    pred_time = time.perf_counter() - start_pred

    # --- Evaluate ---
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')

    print(f"Training time: {train_time:.4f}s | Prediction time: {pred_time:.4f}s")
    print(f"Logistic Regression - Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, xticks_rotation=45, cmap='Blues')
    plt.title("Logistic Regression Confusion Matrix - Test Set")
    plt.tight_layout()
    plt.show()

    # --- Per-Participant Performance ---
    print("\n" + "="*60)
    print("Per-Participant Test Performance (Logistic Regression)")
    print("="*60)

    test_eval = test_dataframe[['Subject', 'Activity']].copy()
    test_eval['pred'] = y_pred

    per_subj_rows = []
    for subj, grp in test_eval.groupby('Subject'):
        a = (grp['Activity'] == grp['pred']).mean()
        f = f1_score(grp['Activity'], grp['pred'], average='macro', zero_division=0)
        per_subj_rows.append((subj, len(grp), a, f))
        print(f"Subject {subj:>2}: acc {a:.4f}, F1 {f:.4f}")

    df_subj = pd.DataFrame(per_subj_rows, columns=['Subject', 'n_samples', 'accuracy', 'macro_F1'])
    print("-" * 60)
    print(f"Mean Acc: {df_subj['accuracy'].mean():.4f} | Std Acc: {df_subj['accuracy'].std():.4f}")
    print(f"Mean F1:  {df_subj['macro_F1'].mean():.4f} | Std F1:  {df_subj['macro_F1'].std():.4f}")
    print(f"Worst:    {df_subj['accuracy'].min():.4f} | Best:    {df_subj['accuracy'].max():.4f}")