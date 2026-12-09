# Combined Full & Preprocessed Models for BIOMD0000000692
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

## ==============================================================================
## SHARED PARAMETERS
## ==============================================================================
# Stoichiometric Matrix
_S = np.array([
    [0, 0, 0, 0, 0, 0, 1, -1, -1, 1],
    [0, 0, 1, -1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, -1, 0, 0],
    [0, 0, 1, -1, 0, 0, -1, 1, 0, 0],
    [1, -1, -1, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, -1, 1],
    [0, 0, 0, 0, -1, 1, 0, 0, 1, -1],
    [-1, 1, 0, 0, 1, -1, 0, 0, 0, 0],
], dtype=float)

# Kinetic parameters
k1 = 19.5
km1 = 0.22
k2 = 40.0
km2 = 0.000108
k3 = 418.0
km3 = 5.5
k4 = 46.5
km4 = 1.2
k5 = 1.2
km5 = 6.36

# Dimensional initial concentrations
NF1_0 = 10
Pi_0 = 1
RasGDP_0 = 0
RasGDP_NF1_0 = 0
RasGDP_minus_NF1_Pi_0 = 0
RasGTP_0 = 1
RasGTP_minus_NF1_0 = 0
RasGTP_minus_NF1_star__0 = 0

## ==============================================================================
## FULL DIMENSIONAL MODEL
## ==============================================================================
LABELS_full = ['$[\\mathrm{NF1}]$', '$[\\mathrm{Pi}]$', '$[\\mathrm{RasGDP}]$', '$[\\mathrm{RasGDP\\_NF1}]$', '$[\\mathrm{RasGDP\\_minus\\_NF1\\_Pi}]$', '$[\\mathrm{RasGTP}]$', '$[\\mathrm{RasGTP\\_minus\\_NF1}]$', '$[\\mathrm{RasGTP\\_minus\\_NF1\\_star\\_}]$']
species_units = ['$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$']
FULL_COLOURS = [f'C{i}' for i in range(len(LABELS_full))]
T_max = 0.6
T_unit = 'sec'

# Default initial condition vector for the full model
X0 = np.array([
    NF1_0,
    Pi_0,
    RasGDP_0,
    RasGDP_NF1_0,
    RasGDP_minus_NF1_Pi_0,
    RasGTP_0,
    RasGTP_minus_NF1_0,
    RasGTP_minus_NF1_star__0,
], dtype=float)

def rhs_matrix_full(t, X):
    X_1 = X[0]
    X_2 = X[1]
    X_3 = X[2]
    X_4 = X[3]
    X_5 = X[4]
    X_6 = X[5]
    X_7 = X[6]
    X_8 = X[7]
    V = np.zeros((10,), dtype=float)
    V[0] = k1 * X_8
    V[1] = km1 * X_5
    V[2] = k2 * X_5
    V[3] = km2 * X_2 * X_4
    V[4] = k3 * X_7
    V[5] = km3 * X_8
    V[6] = k4 * X_4
    V[7] = km4 * X_1 * X_3
    V[8] = k5 * X_1 * X_6
    V[9] = km5 * X_7
    return _S.dot(V)

def rhs_expanded_full(t, X):
    X_1 = X[0]
    X_2 = X[1]
    X_3 = X[2]
    X_4 = X[3]
    X_5 = X[4]
    X_6 = X[5]
    X_7 = X[6]
    X_8 = X[7]
    dXdt = np.zeros((8,), dtype=float)
    dXdt[0] = k4 * X_4 - km4 * X_1 * X_3 - k5 * X_1 * X_6 + km5 * X_7
    dXdt[1] = k2 * X_5 - km2 * X_2 * X_4
    dXdt[2] = k4 * X_4 - km4 * X_1 * X_3
    dXdt[3] = k2 * X_5 - km2 * X_2 * X_4 - k4 * X_4 + km4 * X_1 * X_3
    dXdt[4] = k1 * X_8 - km1 * X_5 - k2 * X_5 + km2 * X_2 * X_4
    dXdt[5] = - k5 * X_1 * X_6 + km5 * X_7
    dXdt[6] = - k3 * X_7 + km3 * X_8 + k5 * X_1 * X_6 - km5 * X_7
    dXdt[7] = - k1 * X_8 + km1 * X_5 + k3 * X_7 - km3 * X_8
    return dXdt

def simulate_full(t_span=(0.0, T_max), Xinit=None, method='Radau', plot=True, rtol=1e-9, atol=1e-12):
    X0_eff = np.asarray(Xinit, dtype=float) if Xinit is not None else X0
    sol = solve_ivp(rhs_matrix_full, t_span, X0_eff, dense_output=True, method=method, rtol=rtol, atol=atol)
    if plot:
        plt.figure(figsize=(10, 6))
        for i, name in enumerate(LABELS_full):
            plt.plot(sol.t, sol.y[i], label=f'{LABELS_full[i]} ({species_units[i]})' if species_units[i] else LABELS_full[i], color=FULL_COLOURS[i])
            plt.xlabel(f'$T$ ({T_unit})' if T_unit else '$T$')
            plt.ylabel('$X_i$')
        plt.title('Full Model Simulation: BIOMD0000000692')
        plt.grid(False)
        plt.legend(fontsize='small', ncol=2)
        plt.show()
    return sol

## ==============================================================================
## PREPROCESSED NON-DIMENSIONAL MODEL
## ==============================================================================
LABELS_preprocessed = ['$y_{1}$ ($\\mathrm{NF1}$)', '$y_{2}$ ($\\mathrm{Pi}$)', '$y_{3}$ ($\\mathrm{RasGDP}$)', '$y_{4}$ ($\\mathrm{RasGDP\\_minus\\_NF1\\_Pi}$)', '$y_{5}$ ($\\mathrm{RasGTP\\_minus\\_NF1\\_star\\_}$)']

# Map each reduced-model variable to the corresponding full-model species index
PREPROCESSED_TO_FULL_IDX = [0, 1, 2, 4, 7]

K_T = 1/k2
t_max = T_max/ K_T

g_1 = k1 / k2
g_2 = km1 / k2
g_3 = (km2 * Pi_0) / k2
g_4 = k3 / k2
g_5 = km3 / k2
g_6 = k4 / k2
g_7 = (km4 * NF1_0) / k2
g_8 = (k5 * NF1_0) / k2
g_9 = km5 / k2
g_10 = RasGTP_0 / NF1_0
g_11 = RasGTP_0 / Pi_0

# Preprocessed Stoichiometric Matrix hat_S
hat_S = np.array([
    [0, 0, 0, 0, 0, 0, g_10, -g_10, -g_10, g_10],
    [0, 0, g_11, -g_11, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, -1, 0, 0],
    [1, -1, -1, 1, 0, 0, 0, 0, 0, 0],
    [-1, 1, 0, 0, 1, -1, 0, 0, 0, 0]
], dtype=float)

Y0 = np.array([
    1.0, # y_1 (x_1)
    1.0, # y_2 (x_2)
    0.0, # y_3 (x_3)
    0.0, # y_4 (x_5)
    0.0  # y_5 (x_8)
], dtype=float)

def rhs_matrix_preprocessed(t, y):
    y_1, y_2, y_3, y_4, y_5 = y
    h_1 = -(1 / g_11) + (1 / g_11) * y_2 - y_3
    h_2 = 1 - (1 / g_10) + (1 / g_10) * y_1 - y_3
    h_3 = (1 / g_10) + (1 / g_11) - (1 / g_10) * y_1 - (1 / g_11) * y_2 + y_3 - y_4 - y_5
    hat_V = np.zeros(10,dtype=float)
    hat_V[0] = g_1 * y_5
    hat_V[1] = g_2 * y_4
    hat_V[2] = y_4
    hat_V[3] = g_3 * y_2 * h_1
    hat_V[4] = g_4 * h_3
    hat_V[5] = g_5 * y_5
    hat_V[6] = g_6 * h_1
    hat_V[7] = g_7 * y_1 * y_3
    hat_V[8] = g_8 * y_1 * h_2
    hat_V[9] = g_9 * h_3
    return hat_S.dot(hat_V)

def simulate_preprocessed(t_span=(0, t_max), Yinit=None, method='Radau', plot=True, rtol=1e-9, atol=1e-12):
    Y0_eff = np.asarray(Yinit, dtype=float) if Yinit is not None else Y0
    sol = solve_ivp(rhs_matrix_preprocessed, t_span, Y0_eff, dense_output=True, method=method, rtol=rtol, atol=atol)
    if plot:
        plt.figure(figsize=(10, 6))
        for i, name in enumerate(LABELS_preprocessed):
            plt.plot(sol.t, sol.y[i], label=name, color=FULL_COLOURS[PREPROCESSED_TO_FULL_IDX[i]])
            plt.xlabel('$t$')
            plt.ylabel('$y_i$')
        plt.title('Preprocessed Model Simulation: BIOMD0000000692')
        plt.grid(False)
        plt.legend(fontsize='small', ncol=2)
        plt.show()
    return sol

## ==============================================================================
## MAIN EXECUTION
## ==============================================================================
sol_full = simulate_full()
sol_preprocessed = simulate_preprocessed()