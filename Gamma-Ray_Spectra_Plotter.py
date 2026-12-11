import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy.interpolate import RegularGridInterpolator

# Load in Fermi-LAT Data
data = pd.read_csv(
    "Fermi-LAT_Data.csv",
    header=None,
    names=["E", "Flux", "bin", "Series"],
    skipinitialspace=True
)

# Use the Red Mean x-positions as the shared energy bin centers so both align vertically
E_shared = data[data["Series"] == "Red Mean"].sort_values("bin")["E"].values

# Define function to plot data points with error bars
def plot_series(series_prefix, color, marker, label, zorder):
    mean_df  = data[data["Series"] == f"{series_prefix} Mean"].sort_values("bin")
    upper_df = data[data["Series"] == f"{series_prefix} Upper Error"].sort_values("bin")
    lower_df = data[data["Series"] == f"{series_prefix} Lower Error"].sort_values("bin")

    y = mean_df["Flux"].values
    yerr_low  = np.maximum(0, y - lower_df["Flux"].values)
    yerr_high = np.maximum(0, upper_df["Flux"].values - y)

    ax.errorbar(
        E_shared, y,
        yerr=[yerr_low, yerr_high],
        fmt=marker,
        color=color,
        markersize=4,
        elinewidth=1.2,
        capsize=2.5,
        zorder=zorder,
        label=label
    )

E_plot = np.geomspace(0.3, 25.0, 400)
delta_omega = 2 * np.pi * (1 - np.cos(np.radians(1.0)))  # ~9.57e-4 sr

# Define Sgr A* spectrum from HESS (converted from TeV^-1 to GeV^-1)
dNdE_sgrA = 2.55e-15 * (E_plot / 1000.0)**(-2.1)
E2_sgrA   = (E_plot**2) * dNdE_sgrA

# Define Galactic Ridge emission from HESS (converted & integrated over delta_omega)
dNdE_ridge = 1.73e-11 * delta_omega * (E_plot / 1000.0)**(-2.29)
E2_ridge   = (E_plot**2) * dNdE_ridge

# Define MSP spectral shape
E2_msp_raw = (E_plot**2) * (E_plot**(-1.5)) * np.exp(-E_plot / 2.8)
target_peak = 1.2e-7  # Adjust to normalize peaks
E2_msp = E2_msp_raw * (target_peak / np.max(E2_msp_raw))

# Define excess fit shape: dN/dE
E2_excess_raw = (E_plot**2) * (E_plot**(-0.99)) * np.exp(-E_plot / 1.92)
E2_excess = E2_excess_raw * (target_peak / np.max(E2_excess_raw))

# Define DM spectral shape

# Load the PPPC 4 DM ID gamma-ray table
df = pd.read_csv("AtProduction_gammas.dat", sep=r"\s+")
masses = np.sort(df["mDM"].unique())
log10x = np.sort(df["Log[10,x]"].unique())

# Replace column names
tau_grid = df[r"\[Tau]"].values.reshape(len(masses), len(log10x))
b_grid   = df["b"].values.reshape(len(masses), len(log10x))

interp_tau = RegularGridInterpolator((masses, log10x), tau_grid, bounds_error=False, fill_value=0.0)
interp_b   = RegularGridInterpolator((masses, log10x), b_grid,   bounds_error=False, fill_value=0.0)

# Set DM parameters
m_dm = 8.9            # GeV
f_tau, f_b = 0.80, 0.20
sigma_v = 5e-27     # cm^3/s
J_avg = 1.9e4         # Average J-factor within 1 deg (for gamma ~ 1.33)

# Evaluate dN/dE
E_gamma = np.geomspace(0.3, m_dm, 300)
log10x_eval = np.log10(E_gamma / m_dm)
pts = np.column_stack([np.full_like(log10x_eval, m_dm), log10x_eval])

dN_dlog10x = f_tau * interp_tau(pts) + f_b * interp_b(pts)
dN_dE = dN_dlog10x / (E_gamma * np.log(10))

# Compute E^2 * flux (GeV cm^-2 s^-1)
prefactor = 2.8e-10 * (sigma_v / 3e-26) * (100.0 / m_dm)**2 * J_avg * delta_omega
E2_flux = (E_gamma**2) * dN_dE * prefactor

# Prompt user for which spectra to display
options_menu = """
Available spectra to plot:
  1. pink   - Fermi-LAT Excess (with HESS Ridge)
  2. red    - Fermi-LAT Excess (without HESS Ridge)
  3. excess - Excess empirical fit
  4. sgra   - Sgr A* (HESS extrapolation)
  5. ridge  - Galactic Ridge (HESS extrapolation)
  6. msp    - Millisecond Pulsars (MSP)
  7. dm     - Dark Matter (8.9 GeV WIMP)
  all       - Plot everything
"""
print(options_menu)
raw_choice = input("Enter choices separated by commas (e.g., red, dm, msp or 2, 7, 6): ").lower()

# Map both numbers and short names to canonical keys
aliases = {
    "1": "pink",   "pink": "pink",
    "2": "red",    "red": "red",
    "3": "excess", "excess": "excess",
    "4": "sgra",   "sgra": "sgra",   "sgr a*": "sgra",
    "5": "ridge",  "ridge": "ridge", "galactic ridge": "ridge",
    "6": "msp",    "msp": "msp",
    "7": "dm",     "dm": "dm",       "dark matter": "dm",
}

tokens = [t.strip() for t in raw_choice.split(",") if t.strip()]
if "all" in tokens or not tokens:
    selected = set(aliases.values())
else:
    selected = {aliases[t] for t in tokens if t in aliases}

# Start plotting
fig, ax = plt.subplots(figsize=(6, 4.5))

if "pink" in selected:
    plot_series("Pink", color="magenta", marker="s",
                label="Fermi-LAT Excess with HESS Ridge Emission", zorder=5)

if "red" in selected:
    plot_series("Red", color="red", marker="o",
                label="Fermi-LAT Excess without HESS Ridge Emission", zorder=6)

if "excess" in selected:
    ax.plot(E_plot, E2_excess, color="orange", lw=1.8, ls="-", alpha=0.8,
            label=r"Excess fit ($\Gamma=0.99, E_{\rm cut}=1.92$ GeV)")

if "sgra" in selected:
    ax.plot(E_plot, E2_sgrA, color="cornflowerblue", lw=1.6, ls="-.",
            label=r"Sgr A* (HESS extrap.)")

if "ridge" in selected:
    ax.plot(E_plot, E2_ridge, color="mediumorchid", lw=1.6, ls=":",
            label=r"Galactic Ridge (HESS extrap.)")

if "msp" in selected:
    ax.plot(E_plot, E2_msp, color="darkseagreen", lw=1.8, ls="--",
            label=r"MSP ($\Gamma=1.5, E_{\rm cut}=2.8$ GeV)")

if "dm" in selected:
    ax.plot(E_gamma, E2_flux, color="black", lw=2, ls="--",
            label=rf"$m_{{\rm DM}} = {m_dm}$ GeV ({int(f_tau*100)}% $\tau^+\tau^-$, {int(f_b*100)}% $b\bar{{b}}$)")

# Format plot
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.3, 25.0)
ax.set_ylim(1e-9, 2e-7)
ax.set_xticks([0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
ax.get_xaxis().set_major_formatter(ScalarFormatter())
ax.set_xlabel(r"$E$ (GeV)", fontsize=12)
ax.set_ylabel(r"$E^2 \, dN/dE$ (GeV cm$^{-2}$ s$^{-1}$)", fontsize=12)
ax.grid(True, which="both", ls=":", alpha=0.4)

if selected:
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

plt.tight_layout()
plt.show()
