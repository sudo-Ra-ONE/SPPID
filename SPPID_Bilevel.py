import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import numpy as np
from functools import partial
import pandas as pd
import os
from jax import random
import time

@partial(jax.jit, static_argnums=(1, 2, 3, 10))
def fast_sppid_solver(x, f_fn, h_fn, g_fn, kp_eq, ki_eq, kd_eq, kp_in, ki_in, dt, N):
    nu = jnp.zeros(h_fn(x).shape)  
    xi = jnp.zeros(g_fn(x).shape)  
    grad_f_fn = jax.grad(f_fn)
    jac_h_fn = jax.jacobian(h_fn)
    jac_g_fn = jax.jacobian(g_fn)
    def sppid_step(carry, _):
        x, nu, xi = carry
        grad_f = grad_f_fn(x)
        J_h = jac_h_fn(x).reshape((-1, len(x)))
        print(J_h.shape)
        J_g = jac_g_fn(x).reshape((-1, len(x)))
        M = jnp.eye(len(x)) + kd_eq * J_h.T @ J_h 
        M_inv = jnp.linalg.inv(M)
        h_val = h_fn(x)
        g_val = g_fn(x)
        eq_term = nu + kp_eq * h_val
        ineq_term = jnp.maximum(0.0, xi + kp_in * g_val) 
        
        # System dynamics
        dot_x = -grad_f.flatten() - jnp.dot(J_h.T, eq_term) - jnp.dot(J_g.T, ineq_term)
        dot_x = M_inv@dot_x
        dot_nu = ki_eq * h_val
        dot_xi = ki_in * (ineq_term - xi)

        # Forward Euler Step
        x_next  = x  + dt * dot_x.reshape(x.shape)
        nu_next = nu + dt * dot_nu.reshape(nu.shape)
        xi_next = xi + dt * dot_xi.reshape(xi.shape)

        return (x_next, nu_next, xi_next), x_next

    init_carry = (x, nu, xi)
    
    final_carry, x_arr = lax.scan(sppid_step, init_carry, None, length=N+1)
    x_arr = jnp.concatenate([x[jnp.newaxis, ...], x_arr], axis=0)
    return x_arr, final_carry[0]

def Follower_matrices(gamma_F, a, D):
    a = jnp.array(a)
    D = jnp.array(D).flatten()
    vec = jnp.array([gamma_F**(j+1) for j in range(len(a))])
    A_1 = jnp.diag(vec)
    A_2 = jnp.diag(2 * a)
    b = jnp.diag(-2 * a) @ D
    A = jnp.concatenate([A_1, A_2], axis=1)
    print(A.shape)
    return A, b

def eq_const(A_eq, b_eq, x):
    CONST1 = A_eq @ x + b_eq
    return CONST1

def ineq_const(x):
    xlf = x[:2*T]
    return -xlf
    
def obj(gamma_L, T, x):
    x_L = x[:T]
    x_F = x[T:2*T]
    c_1 = 10
    c_2 = 10
    cost = 0.0
    for i in range(T):
        cost += (gamma_L**(i+1)) * (-x_L[i] * x_F[i]) + c_1 * (x_F[i]**2) + c_2 * x_F[i]
    return cost

T = 10
gamma_F = 0.95
gamma_L = 0.99
x0 = np.zeros((2*T,))

a = 0.4 * np.random.randint(3, size=(T,)) + 0.1
D = 1.10 * np.random.randint(10, size=(T, 1)) + 3


A_eq, b_eq = Follower_matrices(gamma_F, a, D)
A_eq_np = np.array(A_eq)
b_eq_np = np.array(b_eq)

cons = [{'type': 'eq', 'fun': lambda x: eq_const(A_eq_np, b_eq_np, x)},
        {'type': 'ineq','fun': lambda x: x}]

x_opt = minimize(lambda x: obj(gamma_L, T, x), x0, constraints=cons, bounds=[(-1e8, 1e8)] * len(x0), method='SLSQP')
x_opt = x_opt.x
print('SciPy Optimal X is:', x_opt)
print("Constraint violation:", np.linalg.norm(eq_const(A_eq_np, b_eq_np, x_opt)))
x0_jax = jnp.array(x0)
N_iter = 2000
dt_val = 0.01 
df = pd.DataFrame()

for j in range(6):
    arr_x0 = []
    viol_arr = []
    KKT_gap = []
    for i in range(10):
        key = random.PRNGKey(i)
        x0_jax = jax.random.uniform(key, shape=(2*T,), minval=-20.0, maxval=20.0)
        if j==0:
            kp_val1 = 0
            kp_val2 = 10
            kd_val = 0
            ki_val = 150
        elif j>=2:
            kp_val1 = 15*(j-1)
            kp_val2 = 15*(j-1)
            kd_val = 5
            ki_val = 100
        else:
            kp_val1 = 15
            kp_val2 = 15
            kd_val = 0
            ki_val =100
        
        sol_QP_traj, _= fast_sppid_solver(
            x0_jax, 
            lambda x: obj(gamma_L, T, x), 
            lambda x: eq_const(A_eq, b_eq, x), 
            ineq_const,
            kp_eq=kp_val1, ki_eq=ki_val, kd_eq=kd_val, kp_in= kp_val2, ki_in=100,
            dt=dt_val, N=N_iter)
        x_traj_np = np.array(sol_QP_traj)
        for t in range(len(x_traj_np)):
            viol_arr.append(np.linalg.norm(eq_const(A_eq_np, b_eq_np, x_traj_np[t,:])))
        viol_fin = np.linalg.norm(eq_const(A_eq_np, b_eq_np, sol_QP_traj[-1,:]))
        
        x0 = np.array(x0_jax)
        opts = {'maxiter': 1000, 'ftol': 1e-16}
        x_opt = minimize(lambda x: obj(gamma_L, T, x), x0, constraints=cons, bounds=[(-1e8, 1e8)] * len(x0), method='SLSQP', options = opts)
        x_opt = x_opt.x

        jax_obj = obj(gamma_L, T, sol_QP_traj[-1,:])
        scipy_obj = obj(gamma_L, T, x_opt)

        arr_x0.append(x_traj_np-x_opt)
    x_arr = np.array(arr_x0)
    viol_arr = np.array(viol_arr)
    print(viol_arr.shape)
    x_arr_n = np.linalg.norm(x_arr, axis=2)  # Compute norm across variables for each trajectory
    x_mean_traj = np.mean(x_arr_n, axis=0)
    x_min_traj = np.min(x_arr_n, axis=0)
    x_max_traj = np.max(x_arr_n, axis=0)
    df[f'Cost_Kd_{kd_val}_Kp_{kp_val1}_Kp_{kp_val2}_Ki_{ki_val}_MEAN'] = x_mean_traj
    df[f'Cost_Kd_{kd_val}_Kp_{kp_val1}_Kp_{kp_val2}_Ki_{ki_val}_MIN'] = x_min_traj
    df[f'Cost_Kd_{kd_val}_Kp_{kp_val1}_Kp_{kp_val2}_Ki_{ki_val}_MAX'] = x_max_traj
    x_diff = np.linalg.norm(sol_QP_traj - x_opt, axis=1)
    
    if T ==1:
        df[f'Cost_Kd_{kd_val}_Kp_{kp_val1}_Kp_{kp_val2}_Ki_{ki_val}_X']=x_traj_np[:,0]
        df[f'Cost_Kd_{kd_val}_Kp_{kp_val1}_Kp_{kp_val2}_Ki_{ki_val}_Y']=x_traj_np[:,1]


filename = f'Bilevel_Optimization'+str(T)+'.csv'
folder = "home/results"
if not os.path.exists(folder):
    os.makedirs(folder)

df.to_csv(f'{folder}/{filename}', index=True, index_label='i')
plt.show()