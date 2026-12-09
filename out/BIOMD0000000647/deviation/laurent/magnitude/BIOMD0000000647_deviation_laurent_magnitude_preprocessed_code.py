# Combined Full & Preprocessed Models for BIOMD0000000647
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

## ==============================================================================
## SHARED PARAMETERS
## ==============================================================================
# Stoichiometric Matrix
_S = np.array([
    [0, 0, 1, 0, 0, 0, -1, 1, 0, 0, 0],
    [0, 0, 0, -1, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, -1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, -1, 1, -1, 0, 0, 0],
    [-1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0, 0, -1, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, -1, 1, -1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, -1, 1],
    [-1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, -1, 0, -1, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, -1, 1, -1, 0, 0, 0, 0, 0, 0],
], dtype=float)

# Kinetic parameters
k1 = 0.53
km1 = 0.0072
k2 = 0.0315
k3 = 0.625
km3 = 0.00245
k4 = 0.071
k5 = 0.8
km5 = 0.0075
k6 = 0.87
k7 = 0.92
km7 = 0.00122

# Dimensional initial concentrations
ERK_0 = 0.0
ERKPP_0 = 2.5
MEKPP_0 = 2.5
MEKPP_ERK_0 = 0.0
RKIP_0 = 2.5
RKIPP_0 = 0.0
RKIPP_RP_0 = 0.0
RP_0 = 3.0
Raf1_0 = 2.0
Raf1_RKIP_0 = 0.0
Raf1_RKIP_ERKPP_0 = 0.0

## ==============================================================================
## FULL DIMENSIONAL MODEL
## ==============================================================================
LABELS_full = ['$[\\mathrm{ERK}]$', '$[\\mathrm{ERKPP}]$', '$[\\mathrm{MEKPP}]$', '$[\\mathrm{MEKPP\\_ERK}]$', '$[\\mathrm{RKIP}]$', '$[\\mathrm{RKIPP}]$', '$[\\mathrm{RKIPP\\_RP}]$', '$[\\mathrm{RP}]$', '$[\\mathrm{Raf1}]$', '$[\\mathrm{Raf1\\_RKIP}]$', '$[\\mathrm{Raf1\\_RKIP\\_ERKPP}]$']
species_units = ['$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$', '$\\mathrm{\\mu M}$']
FULL_COLOURS = list(plt.get_cmap('tab20').colors[:len(LABELS_full)])
T_max = 10
T_unit = 'sec'

# Default initial condition vector for the full model
X0 = np.array([
    ERK_0,
    ERKPP_0,
    MEKPP_0,
    MEKPP_ERK_0,
    RKIP_0,
    RKIPP_0,
    RKIPP_RP_0,
    RP_0,
    Raf1_0,
    Raf1_RKIP_0,
    Raf1_RKIP_ERKPP_0,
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
    X_9 = X[8]
    X_10 = X[9]
    X_11 = X[10]
    V = np.zeros((11,), dtype=float)
    V[0] = k1 * X_5 * X_9
    V[1] = km1 * X_10
    V[2] = k2 * X_11
    V[3] = k3 * X_2 * X_10
    V[4] = km3 * X_11
    V[5] = k4 * X_4
    V[6] = k5 * X_1 * X_3
    V[7] = km5 * X_4
    V[8] = k6 * X_7
    V[9] = k7 * X_6 * X_8
    V[10] = km7 * X_7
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
    X_9 = X[8]
    X_10 = X[9]
    X_11 = X[10]
    dXdt = np.zeros((11,), dtype=float)
    dXdt[0] = k2 * X_11 - k5 * X_1 * X_3 + km5 * X_4
    dXdt[1] = - k3 * X_2 * X_10 + km3 * X_11 + k4 * X_4
    dXdt[2] = k4 * X_4 - k5 * X_1 * X_3 + km5 * X_4
    dXdt[3] = - k4 * X_4 + k5 * X_1 * X_3 - km5 * X_4
    dXdt[4] = - k1 * X_5 * X_9 + km1 * X_10 + k6 * X_7
    dXdt[5] = k2 * X_11 - k7 * X_6 * X_8 + km7 * X_7
    dXdt[6] = - k6 * X_7 + k7 * X_6 * X_8 - km7 * X_7
    dXdt[7] = k6 * X_7 - k7 * X_6 * X_8 + km7 * X_7
    dXdt[8] = - k1 * X_5 * X_9 + km1 * X_10 + k2 * X_11
    dXdt[9] = k1 * X_5 * X_9 - km1 * X_10 - k3 * X_2 * X_10 + km3 * X_11
    dXdt[10] = - k2 * X_11 + k3 * X_2 * X_10 - km3 * X_11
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
        plt.title('Full Model Simulation: BIOMD0000000647')
        plt.grid(False)
        plt.legend(fontsize='small', ncol=2)
        plt.show()
    return sol

## ==============================================================================
## PREPROCESSED NON-DIMENSIONAL MODEL
## ==============================================================================
LABELS_preprocessed = ['$y_{1}$ ($\\mathrm{ERKPP}$)', '$y_{2}$ ($\\mathrm{MEKPP}$)', '$y_{3}$ ($\\mathrm{RKIP}$)', '$y_{4}$ ($\\mathrm{RP}$)', '$y_{5}$ ($\\mathrm{Raf1}$)', '$y_{6}$ ($\\mathrm{Raf1\\_RKIP\\_ERKPP}$)']

# Map each reduced-model variable to the corresponding full-model species index
PREPROCESSED_TO_FULL_IDX = [1, 2, 4, 7, 8, 10]

K_T = 1/k2
t_max = T_max/ K_T

g_1 = (k1 * RKIP_0) / k2
g_2 = km1 / k2
g_3 = (k3 * ERKPP_0) / k2
g_4 = km3 / k2
g_5 = k4 / k2
g_6 = (k5 * MEKPP_0) / k2
g_7 = km5 / k2
g_8 = k6 / k2
g_9 = (k7 * RP_0) / k2
g_10 = km7 / k2
g_11 = Raf1_0 / ERKPP_0
g_12 = Raf1_0 / MEKPP_0
g_13 = Raf1_0 / RKIP_0
g_14 = Raf1_0 / RP_0

# Preprocessed Stoichiometric Matrix hat_S
hat_S = np.array([
    [0, 0, 0, -g_11, g_11, g_11, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, g_12, -g_12, g_12, 0, 0, 0],
    [-g_13, g_13, 0, 0, 0, 0, 0, 0, g_13, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, g_14, -g_14, g_14],
    [-1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, -1, 1, -1, 0, 0, 0, 0, 0, 0]
], dtype=float)

Y0 = np.array([
    1.0, # y_1 (x_2)
    1.0, # y_2 (x_3)
    1.0, # y_3 (x_5)
    1.0, # y_4 (x_8)
    1.0, # y_5 (x_9)
    0.0  # y_6 (x_11)
], dtype=float)

def rhs_matrix_preprocessed(t, y):
    y_1, y_2, y_3, y_4, y_5, y_6 = y
    h_1 = (1 / g_11) - (1 / g_12) - (1 / g_11) * y_1 + (1 / g_12) * y_2 - y_6
    h_2 = (1 / g_12) * (1 - y_2)
    h_3 = (1 / g_13) - 1 - (1 / g_14) - (1 / g_13) * y_3 + (1 / g_14) * y_4 + y_5
    h_4 = (1 / g_14) * (1 - y_4)
    h_5 = 1 - y_5 - y_6
    hat_V = np.zeros(11,dtype=float)
    hat_V[0] = g_1 * y_3 * y_5
    hat_V[1] = g_2 * h_5
    hat_V[2] = y_6
    hat_V[3] = g_3 * y_1 * h_5
    hat_V[4] = g_4 * y_6
    hat_V[5] = g_5 * h_2
    hat_V[6] = g_6 * y_2 * h_1
    hat_V[7] = g_7 * h_2
    hat_V[8] = g_8 * h_4
    hat_V[9] = g_9 * y_4 * h_3
    hat_V[10] = g_10 * h_4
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
        plt.title('Preprocessed Model Simulation: BIOMD0000000647')
        plt.grid(False)
        plt.legend(fontsize='small', ncol=2)
        plt.show()
    return sol

## ==============================================================================
## MAIN EXECUTION
## ==============================================================================
sol_full = simulate_full()
sol_preprocessed = simulate_preprocessed()