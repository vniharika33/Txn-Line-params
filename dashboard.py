import streamlit as st
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
import joblib
import matplotlib.pyplot as plt

# 🔹 Standing Wave Plot Function
def plot_voltage_magnitude(Gamma, beta, V_plus=1, z_max=10, num_points=1000):
    z = np.linspace(0, z_max, num_points)
    V_z = V_plus * np.abs(1 + Gamma * np.exp(-2j * beta * z))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(z, V_z, label='|V(z)|', color='blue')
    ax.set_xlabel("Distance along line (z) [m]")
    ax.set_ylabel("Voltage Magnitude |V(z)|")
    ax.set_title("Standing Wave Pattern for Voltage Magnitude")
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)

def plot_current_magnitude(Gamma, beta, I_plus=1, z_max=10, num_points=1000):
    z = np.linspace(0, z_max, num_points)
    I_z = I_plus * np.abs(1 - Gamma * np.exp(-2j * beta * z))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(z, I_z, label='|I(z)|', color='orange')
    ax.set_xlabel("Distance along line (z) [m]")
    ax.set_ylabel("Current Magnitude |I(z)|")
    ax.set_title("Standing Wave Pattern for Current Magnitude")
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)

def plot_voltage_waveform(Gamma, beta, V_plus=1, z_max=10, num_points=1000):
    """
    Plots the sinusoidal standing wave for voltage: Re[V(z)]
    """
    z = np.linspace(0, z_max, num_points)
    phi = np.angle(Gamma)
    mag = np.abs(Gamma)

    V_z = V_plus * (np.cos(beta * z) + mag * np.cos(beta * z + phi))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(z, V_z, label='Re[V(z)]', color='purple')
    ax.set_xlabel("Distance along line (z) [m]")
    ax.set_ylabel("Voltage V(z)")
    ax.set_title("Sinusoidal Standing Wave for Voltage")
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)

def plot_current_waveform(Gamma, beta, I_plus=1, z_max=10, num_points=1000):
    """
    Plots the sinusoidal standing wave for current: Re[I(z)]
    """
    z = np.linspace(0, z_max, num_points)
    phi = np.angle(Gamma)
    mag = np.abs(Gamma)

    I_z = I_plus * (np.cos(beta * z) - mag * np.cos(beta * z + phi))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(z, I_z, label='Re[I(z)]', color='green')
    ax.set_xlabel("Distance along line (z) [m]")
    ax.set_ylabel("Current I(z)")
    ax.set_title("Sinusoidal Standing Wave for Current")
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)

# 🔹 Dashboard Title
st.title("Transmission Line Parameter Predictor")

# 🔹 User Inputs
R = st.number_input("Resistance R (Ω/m)", value=0.01)
L = st.number_input("Inductance L (H/m)", value=1e-7)
G = st.number_input("Conductance G (S/m)", value=1e-9)
C = st.number_input("Capacitance C (F/m)", value=1e-11)
f = st.number_input("Frequency f (Hz)", value=1e8)
ZL = st.number_input("Load Impedance ZL (Ω)", value=50)

# 🔹 Feature Engineering
omega = 2 * np.pi * f
features = pd.DataFrame([{
    'R': R, 'L': L, 'G': G, 'C': C, 'f': f, 'ZL': ZL, 'omega': omega,
    'log_R': np.log(R), 'log_f': np.log(f),
    'RC': R * C, 'LG': L * G,
    'RG': R * G, 'RL_ratio': R / L, 'GC_ratio': G / C,
    'ZL_Z0_ratio': ZL / 50  # placeholder Z0_real
}])

# 🔹 Load Trained Model and Predict
try:
    model = joblib.load("multi_model.pkl")
    prediction = model.predict(features)[0]
    Z0_real = prediction[0]
    Z0_imag = prediction[1]
    alpha = prediction[2]
    beta = prediction[3]

    st.subheader("Predicted Parameters:")
    st.write(f"Re(Z₀): {Z0_real:.4f} Ω")
    st.write(f"Im(Z₀): {Z0_imag:.4f} Ω")
    st.write(f"α (attenuation): {alpha:.4f} Np/m")
    st.write(f"β (phase constant): {beta:.4f} rad/m")

    # 🔹 Compute Gamma from predicted Z₀
    Z0 = complex(Z0_real, Z0_imag)
    Gamma = (ZL - Z0) / (ZL + Z0)

    # 🔹 Standing Wave Plot Trigger
    if st.button("Plot Standing Voltage Magnitude Wave"):
        plot_voltage_magnitude(Gamma, beta)
    if st.button("Plot Standing Current Magnitude Wave"):
        plot_current_magnitude(Gamma, beta)
    if st.button("Plot Sinusoidal Voltage Waveform"):
        plot_voltage_waveform(Gamma, beta)
    if st.button("Plot Sinusoidal Current Waveform"):
        plot_current_waveform(Gamma, beta)
except:
    st.warning("Model file not found. Please train and save your model as 'multi_model.pkl'.")