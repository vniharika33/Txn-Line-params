import numpy as np
import matplotlib.pyplot as plt

# --- Transmission Line Parameter Calculator ---
def transmission_line_params(Rp, Lp, Gp, Cp, freq, ZL):
    """
    Calculates key transmission line parameters.
    
    Parameters:
    Rp, Lp, Gp, Cp : per-unit-length resistance, inductance, conductance, capacitance
    freq : frequency in Hz
    ZL : load impedance (complex)
    
    Returns:
    Dictionary of computed parameters
    """
    omega = 2 * np.pi * freq

    # Propagation constant γ
    gamma = np.sqrt((Rp + 1j * omega * Lp) * (Gp + 1j * omega * Cp))

    # Characteristic impedance Z0
    Z0 = np.sqrt((Rp + 1j * omega * Lp) / (Gp + 1j * omega * Cp))

    # Attenuation and phase constants
    alpha = np.real(gamma)
    beta = np.imag(gamma)

    # Reflection coefficient Γ
    Gamma = (ZL - Z0) / (ZL + Z0)

    # Voltage Standing Wave Ratio (VSWR)
    VSWR = (1 + abs(Gamma)) / (1 - abs(Gamma))

    return {
        "gamma": gamma,
        "Z0": Z0,
        "alpha": alpha,
        "beta": beta,
        "Gamma": Gamma,
        "VSWR": VSWR
    }

# --- Voltage Waveform Plotting ---
def plot_voltage_waveform(V_plus, Gamma, beta, z_range):
    """
    Plots voltage waveform along the transmission line.
    
    Parameters:
    V_plus : amplitude of forward wave
    Gamma : reflection coefficient
    beta : phase constant
    z_range : numpy array of positions along the line
    """
    V_minus = Gamma * V_plus
    Vz = V_plus * np.exp(-1j * beta * z_range) + V_minus * np.exp(1j * beta * z_range)

    plt.figure(figsize=(10, 4))
    plt.plot(z_range, np.abs(Vz), label='|V(z)|')
    plt.title("Voltage Waveform Along Transmission Line")
    plt.xlabel("Distance z (m)")
    plt.ylabel("Voltage Magnitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

# --- Try It Out ---
if __name__ == "__main__":
    # Sample parameters
    Rp = 0.1      # ohm/m
    Lp = 2e-7     # H/m
    Gp = 1e-9     # S/m
    Cp = 1e-11    # F/m
    freq = 1e9    # 1 GHz
    ZL = 75 + 0j  # Load impedance

    # Compute parameters
    params = transmission_line_params(Rp, Lp, Gp, Cp, freq, ZL)
    print("Computed Parameters:")
    for key, value in params.items():
        print(f"{key}: {value}")

    # Plot voltage waveform
    z = np.linspace(0, 1, 500)  # 1 meter line
    plot_voltage_waveform(V_plus=1, Gamma=params["Gamma"], beta=params["beta"], z_range=z)