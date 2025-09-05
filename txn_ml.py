import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

# 🔹 Step 1: Synthetic Dataset Generator
def generate_dataset(n_samples=2000):
    data = []
    for _ in range(n_samples):
        R = np.random.uniform(1e-3, 1e-1)
        L = np.random.uniform(1e-7, 1e-6)
        G = np.random.uniform(1e-9, 1e-7)
        C = np.random.uniform(1e-11, 1e-10)
        f = np.random.uniform(1e6, 1e9)
        ZL = np.random.uniform(20, 100)

        omega = 2 * np.pi * f
        Z0 = np.sqrt((R + 1j * omega * L) / (G + 1j * omega * C))
        gamma = np.sqrt((R + 1j * omega * L) * (G + 1j * omega * C))
        alpha = np.real(gamma)
        beta = np.imag(gamma)
        Gamma = (ZL - Z0) / (ZL + Z0)

        data.append({
            'R': R, 'L': L, 'G': G, 'C': C, 'f': f, 'ZL': ZL,
            'omega': omega,
            'log_R': np.log(R), 'log_f': np.log(f),
            'RC': R * C, 'LG': L * G,
            'Z0_real': np.real(Z0), 'Z0_imag': np.imag(Z0),
            'alpha': alpha, 'beta': beta,
            'Gamma_real': np.real(Gamma), 'Gamma_imag': np.imag(Gamma),
            'RG': R * G,
            'RL_ratio': R / L,
            'GC_ratio': G / C,
            'ZL_Z0_ratio': ZL / np.real(Z0)
        })

    return pd.DataFrame(data)

# 🔹 Step 2: Load Data
df = generate_dataset()
features = [
    'R', 'L', 'G', 'C', 'f', 'ZL', 'omega',
    'log_R', 'log_f', 'RC', 'LG',
    'RG', 'RL_ratio', 'GC_ratio', 'ZL_Z0_ratio'
]
targets = ['Z0_real', 'Z0_imag', 'alpha', 'beta']

X = df[features]
y = df[targets]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🔹 Step 3: Train Multi-Output Model
base_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

multi_model = MultiOutputRegressor(base_model)
multi_model.fit(X_train, y_train)

import joblib
joblib.dump(multi_model, "multi_model.pkl")


y_pred = multi_model.predict(X_test)

# 🔹 Step 4: Split Predictions for Plotting
y_test_Z0_real = y_test['Z0_real']
y_pred_Z0_real = y_pred[:, 0]

y_test_Z0_imag = y_test['Z0_imag']
y_pred_Z0_imag = y_pred[:, 1]

y_test_alpha = y_test['alpha']
y_pred_alpha = y_pred[:, 2]

y_test_beta = y_test['beta']
y_pred_beta = y_pred[:, 3]

# 🔹 Step 5: Plot All Predictions in 2×2 Grid
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# Re(Z0)
axs[0, 0].scatter(y_test_Z0_real, y_pred_Z0_real, alpha=0.6, edgecolors='k')
axs[0, 0].plot([min(y_test_Z0_real), max(y_test_Z0_real)],
               [min(y_test_Z0_real), max(y_test_Z0_real)], 'r--')
axs[0, 0].set_title("Re(Z₀)")
axs[0, 0].set_xlabel("True")
axs[0, 0].set_ylabel("Pred")

# Im(Z0)
axs[0, 1].scatter(y_test_Z0_imag, y_pred_Z0_imag, alpha=0.6, edgecolors='k')
axs[0, 1].plot([min(y_test_Z0_imag), max(y_test_Z0_imag)],
               [min(y_test_Z0_imag), max(y_test_Z0_imag)], 'r--')
axs[0, 1].set_title("Im(Z₀)")
axs[0, 1].set_xlabel("True")
axs[0, 1].set_ylabel("Pred")

# Alpha
axs[1, 0].scatter(y_test_alpha, y_pred_alpha, alpha=0.6, edgecolors='k')
axs[1, 0].plot([min(y_test_alpha), max(y_test_alpha)],
               [min(y_test_alpha), max(y_test_alpha)], 'r--')
axs[1, 0].set_title("α")
axs[1, 0].set_xlabel("True")
axs[1, 0].set_ylabel("Pred")

# Beta
axs[1, 1].scatter(y_test_beta, y_pred_beta, alpha=0.6, edgecolors='k')
axs[1, 1].plot([min(y_test_beta), max(y_test_beta)],
               [min(y_test_beta), max(y_test_beta)], 'r--')
axs[1, 1].set_title("β")
axs[1, 1].set_xlabel("True")
axs[1, 1].set_ylabel("Pred")

plt.tight_layout()
plt.show()

results = pd.DataFrame({
    'True_Z0_real': y_test_Z0_real,
    'Pred_Z0_real': y_pred_Z0_real,
    'True_Z0_imag': y_test_Z0_imag,
    'Pred_Z0_imag': y_pred_Z0_imag,
    'True_alpha': y_test_alpha,
    'Pred_alpha': y_pred_alpha,
    'True_beta': y_test_beta,
    'Pred_beta': y_pred_beta
})
results.to_csv('multi_output_predictions.csv', index=False)

