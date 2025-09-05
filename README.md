

```markdown
# Transmission Line Parameter Predictor 📡

This dashboard predicts key transmission line parameters using a trained machine learning model and visualizes standing wave behavior for both voltage and current — including magnitude and sinusoidal waveforms.

---

## 🔧 Features

- Predicts:
  - Real and imaginary parts of characteristic impedance (Z₀)
  - Attenuation constant (α)
  - Phase constant (β)
- Computes reflection coefficient (Γ)
- Plots:
  - Voltage magnitude |V(z)|
  - Current magnitude |I(z)|
  - Sinusoidal voltage waveform Re[V(z)]
  - Sinusoidal current waveform Re[I(z)]

---

## 📦 Files Included

- `dashboard.py` – Streamlit interface for user inputs, predictions, and plots  
- `multi_model.pkl` – Trained multi-output XGBoost model  
- `txn_ml.py` – Model training script (optional)  
- `multi_output_predictions.csv` – Sample output (optional)  
- `README.md` – Project overview and setup instructions

---

## 🚀 How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/transmission-line-dashboard.git
   cd transmission-line-dashboard
   ```

2. **Install dependencies**
   ```bash
   pip install streamlit xgboost pandas matplotlib scikit-learn
   ```

3. **Launch the dashboard**
   ```bash
   streamlit run dashboard.py
   ```

---

## 📈 Model Accuracy

- Trained on 100+ synthetic samples using transmission line equations  
- R² scores > 0.97 for all predicted parameters  
- Validated using 2×2 grid of predicted vs actual plots

---

## 📊 Visualization Highlights

- Voltage and current magnitude plots show standing wave patterns  
- Sinusoidal waveforms reveal phase relationships and λ/4 spacing  
- Interactive sliders and buttons for dynamic analysis



