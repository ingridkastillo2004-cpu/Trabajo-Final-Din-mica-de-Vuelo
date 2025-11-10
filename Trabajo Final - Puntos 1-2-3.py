# ============================================
# File: RCAM_flight_dynamics_simulator.py
# Author: Ingrid Castillo, Juan Jesús Quesada and Maykol Echeverry
# Date: 10-Nov-2025
# Description: 
# Program to transform and visualize vector expressed in different coordinate vectors
# ============================================""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import math


def xdot(X, U):
    """Devuelve xdot dado el estado X (9x) y el vector de controles U (5x1).
    X: array-like shape (9,) -> [u, v, w, p, q, r, phi, theta, psi]
    U: array-like shape (5,) -> [delta_a, delta_e, delta_r, T1, T2]
    """

    # ----- NORMALIZAR ENTRADA -----
    X = np.asarray(X, dtype=float).flatten()
    U = np.asarray(U, dtype=float).flatten()

    # Unpack estados
    x1, x2, x3, x4, x5, x6, x7, x8, x9 = X
    u1_inicial, u2_inicial, u3_inicial, u4_inicial, u5_inicial = U

    # ----- CONSTANTES -----
    mass = 120000.0
    cbar = 6.6
    b = 44.8
    lt = 24.8
    S = 260.0
    St = 64.0
    rho = 1.225
    g = 9.81

    x_cg, y_cg, z_cg = 0.23*cbar, 0.0, 0.10*cbar
    x_ac, y_ac, z_ac = 0.12*cbar, 0.0, 0.0
    x_apt1, y_apt1, z_apt1 = 0.0, 7.94, 1.9
    x_apt2, y_apt2, z_apt2 = 0.0, -7.94, 1.9

    # Paso 1 SATURACION 
    u1 = np.clip(u1_inicial, -25*np.pi/180, 25*np.pi/180)
    u2 = np.clip(u2_inicial, -25*np.pi/180, 10*np.pi/180)
    u3 = np.clip(u3_inicial, -30*np.pi/180, 30*np.pi/180)
    u4 = np.clip(u4_inicial, 0.5*np.pi/180, 10*np.pi/180)
    u5 = np.clip(u5_inicial, 0.5*np.pi/180, 10*np.pi/180)

    # Paso 2 Variables intermedias
    Va = max(np.sqrt(x1**2 + x2**2 + x3**2), 1e-6)
    alpha = np.arctan2(x3, x1)
    beta = np.arcsin(np.clip(x2 / Va, -1.0, 1.0))
    Q = 0.5 * rho * Va**2

    w_be = np.array([x4, x5, x6])
    Vb = np.array([x1, x2, x3])

    # Paso 3 Coeficientes no dimensionales de las fuerzas en Fs
    # Wing boody
    alpha_0 = np.deg2rad(-11.5)
    n = 5.5
    alpha_transition = np.deg2rad(14.5)
    a3, a2, a1, a0 = -768.5, 609.2, -155.2, 15.212
    dEpsilon_dAlpha = 0.25

    if alpha <= alpha_transition:
        CL_wb = n * (alpha - alpha_0)
    else:
        CL_wb = a3*alpha**3 + a2*alpha**2 + a1*alpha + a0
        
    
    # Tail
    epsilon = dEpsilon_dAlpha*(alpha - alpha_0)
    alpha_tail = alpha - epsilon + u2 + (1.3*x5*lt/Va)
    CL_t = 3.1*(St/S)*alpha_tail
    
    # Coeficiente total de lift
    CL = CL_wb + CL_t
    
    # Coeficiente total de drag
    CD = 0.13 + 0.07 * ((5.5*alpha + 0.654)**2)
    
    # Coeficiente total de sideforce
    Cy = -16*beta + 0.24*u3
    
    # Rotación de Fs a Fw
    C_w_s_beta = np.array([[ math.cos(beta), math.sin(beta), 0 ],
                   [ -math.sin(beta),  math.cos(beta), 0 ],
                   [    0,           0,               1 ]
                   ]) 
    CF_S = np.array([[-CD],
                  [Cy],
                  [CL]])
    
    CF_w = C_w_s_beta @ CF_S

    # Paso 4 , Fuerzas aerodinámicas en Fb
    FA_S = np.array([[-CD*Q*S],
                     [ Cy*Q*S],
                     [-CL*Q*S]])

    C_b_s_alpha = np.array([[ math.cos(alpha), 0.0, -math.sin(alpha)],
                            [ 0.0, 1.0, 0.0],
                            [ math.sin(alpha), 0.0,  math.cos(alpha)]])

    FA_b = C_b_s_alpha @ FA_S

    # Paso 5, Coeficiente no dimensional del momento aerodinámico alrededor del AC
    n_bar = np.array([[-1.4*beta],
                      [-0.59 - 3.1*((St*lt)/(S*cbar))*(alpha - epsilon)],
                      [(1.0 - (alpha*180.0/(15.0*np.pi)))*beta]])

    dCm_dx = cbar/Va * np.array([[-11.0, 0.0, 5.0],
                                 [ 0.0, -4.03*(St*(lt**2)/(S*cbar**2)), 0.0],
                                 [ 1.7, 0.0, -11.5*beta]])

    dCm_du = np.array([[-0.6, 0.0, 0.22],
                       [ 0.0, -3.1*((St*lt)/(S*cbar)), 0.0],
                       [ 0.0, 0.0, -0.63]])

    u_vec = np.array([[u1],[u2],[u3]])

    CMac_b = n_bar + dCm_dx @ w_be.reshape(3,1) + dCm_du @ u_vec
    
    # Paso 6, Momento aerodinamico alrededor del AC en Fb
    MAac_b = CMac_b * Q * S * cbar

    # Paso 7, Momento aerodinamico alrededor del CG en Fb
    rcg_b  = np.array([x_cg, y_cg, z_cg])
    rac_b  = np.array([x_ac, y_ac, z_ac])

    MAcg_b = MAac_b + np.cross(FA_b.flatten(), (rcg_b - rac_b)).reshape(3,1)

    # Paso 8, Efectos de propulsión
    F1, F2 = u4*mass*g, u5*mass*g
    F_E_b = np.array([[F1 + F2],[0],[0]])

    mu_1_b = np.array([x_cg-x_apt1, y_apt1-y_cg, z_cg-z_apt1])
    mu_2_b = np.array([x_cg-x_apt2, y_apt2-y_cg, z_cg-z_apt2])

    MEcg_b = (np.cross(mu_1_b, np.array([F1,0,0])) +
              np.cross(mu_2_b, np.array([F2,0,0]))).reshape(3,1)

    # Paso 9, Efectos de gravedad
    Fg_b = mass * np.array([[-g*math.sin(x8)],
                            [ g*math.cos(x8)*math.sin(x7)],
                            [ g*math.cos(x8)*math.cos(x7)]])

    # Paso 10, Forma explicita de primer orden
    F_b = Fg_b + F_E_b + FA_b
    x1to3_dot = (1.0/mass)*F_b.flatten() - np.cross(w_be, Vb)

    I_geo = np.array([[40.07,0,-2.098],
                      [0,64,0],
                      [-2.098,0,99.92]])
    I_b = mass * I_geo
    I_b_inv = np.linalg.inv(I_b)

    Mcg_total = MEcg_b + MAcg_b
    x4to6_dot = I_b_inv @ (Mcg_total - np.cross(w_be, I_b @ w_be).reshape(3,1))
    x4to6_dot = x4to6_dot.flatten()

    T_euler = np.array([[1, math.sin(x7)*math.tan(x8), math.cos(x7)*math.tan(x8)],
                        [0, math.cos(x7), -math.sin(x7)],
                        [0, math.sin(x7)*math.cos(x8), math.cos(x7)*math.cos(x8)]])

    x7to9_dot = (T_euler @ w_be).flatten()

    return np.concatenate([x1to3_dot, x4to6_dot, x7to9_dot])

# ============================================================
# FUNCION DE PLOTEO (igual que antes)
# ============================================================
def plot_states(sol, titulo):
    labels = ["u", "v", "w", "p", "q", "r", "phi", "theta", "psi"]
    plt.figure(figsize=(12, 8))
    for i in range(9):
        plt.subplot(3, 3, i+1)
        plt.plot(sol.t, sol.y[i])
        plt.title(labels[i])
        plt.xlabel("Tiempo [s]")
        plt.ylabel(labels[i])
        plt.grid(True)
    plt.suptitle(titulo, fontsize=14)
    plt.tight_layout()
    plt.show()
    
# Control constante usado en PUNTO 2
def control_constante(t):
    return np.array([[0.0, -0.1, 0.0, 0.08, 0.08]]).T

# Control para alerones (PUNTO 3)
def control_alerones(t):
    delta_a = 0.0873 if 30.0 <= t <= 32.0 else 0.0  # +5° por 2 s
    return np.array([[delta_a, -0.1, 0.0, 0.08, 0.08]]).T

def make_wrapper(control_func):
    def wrapper(t, X):
        U = control_func(t)
        return xdot(X, U)
    return wrapper

# ============================================================
# PUNTO 2 - INTEGRACION BASE (CONTROLES CONSTANTES)
# ============================================================
if __name__ == '__main__':
    print("=== PUNTO 2: Integración base ===")
    X0 = np.array([85.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0])

    wrapper2 = make_wrapper(control_constante)
    sol2 = solve_ivp(wrapper2, (0.0, 180), X0, t_eval=np.arange(0, 180, 1))
    # Simula cómo evoluciona el estado del avión durante 1 hora, empezando en la condición inicial X0, aplicando el control fijo, y guardando la evolución cada 3 minutos.
    plot_states(sol2, "PUNTO 2 - Dinámica sin perturbaciones")



    # ============================================================
    # PUNTO 3 - DEFLEXIÓN DE ALERONES +5° DURANTE 2 s (t=30–32 s)
    # ============================================================
    print("=== PUNTO 3: Deflexión de alerones ===")
    wrapper3 = make_wrapper(control_alerones)
    sol3 = solve_ivp(wrapper3, (0.0, 200.0), X0, t_eval=np.linspace(0, 200, 300))
    plot_states(sol3, "PUNTO 3 - Respuesta a deflexión de alerones")

