
import matplotlib.pyplot as plt

gamma_labels = ['1e-6', '3e-6', '1e-5', '3e-5', '1e-4', '3e-4', '1e-3', '3e-3', '1e-2', '3e-2']
# Note: x-axis is log scale
gamma_values = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]

cv_f1 = [0.9111, 0.9225, 0.9299, 0.9298, 0.9316, 0.9311, 0.9265, 0.9105, 0.8449, 0.5115]
train_f1 = [0.9498, 0.9716, 0.9825, 0.9875, 0.9922, 0.9971, 1.0000, 1.0000, 1.0000, 1.0000]
n_sv = [4067, 2828, 1856, 1362, 1115, 1126, 1510, 2408, 4609, 7115]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Top plot: F1 Scores
ax1.plot(gamma_values, train_f1, marker='o', label='Train Macro-F1', color='blue')
ax1.plot(gamma_values, cv_f1, marker='s', label='CV Macro-F1 (Unseen Subjects)', color='green', linewidth=2)
ax1.set_xscale('log')
ax1.set_ylabel('Macro-F1 Score')
ax1.set_title('Model Performance vs. Gamma (C=100)')
ax1.axvline(x=3e-4, color='red', linestyle='--', label='Optimal Gamma (3e-4)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Bottom plot: Support Vectors & Prediction Time
ax2.plot(gamma_values, n_sv, marker='^', color='purple', label='Number of Support Vectors')
ax2.set_xscale('log')
ax2.set_ylabel('Support Vectors', color='purple')
ax2.set_xlabel('Gamma (Log Scale)')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()