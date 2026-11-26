import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
import matplotlib.pyplot as plt
import numpy as np
from functools import partial
# from sppid_ineq import sqp_solver
from scipy.optimize import minimize
from jax import random
import pandas as pd
import os

N = 50
# key = random.PRNGKey(0)

@partial(jax.jit, static_argnames=('N_steps',))
def fast_sppid_solver(d0, grad_f_val, hess_f_val, A_eq, b_eq, A_ineq, b_ineq, 
                      kp_eq, ki_eq, kd_eq, kp_in, ki_in, N_steps, dt):
    
    # Track sizes based on the incoming boundary arrays
    nu = jnp.zeros(b_eq.shape, dtype=d0.dtype)  
    xi = jnp.zeros(b_ineq.shape, dtype=d0.dtype)  
    
    def sppid_step(carry, _):
        d, nu, xi = carry
        
        # Analytical QP subproblem updates
        grad_qp = hess_f_val @ d + grad_f_val
        J_h = A_eq
        J_g = A_ineq
        
        M = jnp.eye(len(d), dtype=d.dtype) + kd_eq * J_h.T @ J_h 
        M_inv = jnp.linalg.inv(M)
        
        h_val = J_h @ d + b_eq
        g_val = J_g @ d + b_ineq
        
        eq_term = nu + kp_eq * h_val
        ineq_term = jnp.maximum(0.0, xi + kp_in * g_val) 
        # noise = 0.0 * random.normal(random.PRNGKey(0), shape=d.shape)  # Add small noise for exploration
        dot_d = -grad_qp - J_h.T @ eq_term - J_g.T @ ineq_term
        dot_d = M_inv @ dot_d

        dot_nu = ki_eq * h_val
        dot_xi = ki_in * (ineq_term - xi)

        d_next  = d  + dt * dot_d
        nu_next = nu + dt * dot_nu
        xi_next = xi + dt * dot_xi

        return (d_next, nu_next, xi_next), d_next

    init_carry = (d0, nu, xi)
    final_carry, d_arr = lax.scan(sppid_step, init_carry, None, length=N_steps)
    return d_arr, final_carry[0]


@partial(jax.jit, static_argnames=('N_steps',))
def PDGD_SOlVER(d0, grad_f_val, hess_f_val, A_ineq, b_ineq,rho,eta, N_steps, dt):
    # Track sizes based on the incoming boundary arrays
    xi = jnp.zeros(b_ineq.shape, dtype=d0.dtype)  
    m = b_ineq.shape[0]
    def sppid_step(carry, _):
        d, xi = carry
        
        # Analytical QP subproblem updates
        grad_qp = hess_f_val @ d + grad_f_val
        J_g = A_ineq
        
        M_inv = jnp.linalg.inv(M)
        
        g_val = J_g @ d + b_ineq
        
        ineq_term = jnp.maximum(0.0, xi + rho * g_val)
        # noise = 0.0 * random.normal(random.PRNGKey(0), shape=d.shape)  # Add small noise for exploration
        dot_d = -grad_qp - J_g.T @ ineq_term
        dot_d = M_inv @ dot_d

        dot_xi = eta/rho * (ineq_term - xi)

        d_next  = d  + dt * dot_d
        xi_next = xi + dt * dot_xi

        return (d_next, xi_next), d_next

    init_carry = (d0, xi)
    final_carry, d_arr = lax.scan(sppid_step, init_carry, None, length=N_steps)
    return d_arr, final_carry[0]

# --- 2. THE OUTER SQP SOLVER ---
def sqp_solver(f, g, h, x0, tol=1e-4, kp_eq=0.10, ki_eq=5000.1, kd_eq=100, kp_in=0.1, ki_in=1000, N=1000):
    if x0 is None:
        raise ValueError("Initial guess x0 must be provided.")
        
    if g is None:
        g = lambda x: jnp.array([], dtype=jnp.float64)
    if h is None:
        h = lambda x: jnp.array([], dtype=jnp.float64)

    x = jnp.array(x0, dtype=jnp.float64)
    d0 = jnp.zeros_like(x)

    grad_f = jax.grad(f)
    hess_f = jax.hessian(f)
    
    jac_g = jax.jacobian(g)
    jac_h = jax.jacobian(h)

    print(f"Starting SQP Optimization...")
    print(f"Iter 0: x = {x}, f(x) = {f(x)}")
    x_arr = [x]
    
    for i in range(N):
        f_val = f(x)
        g_val = g(x)
        h_val = h(x)
        
        grad_f_val = grad_f(x)
        hess_f_val = hess_f(x) 
        
        jac_g_val = jac_g(x)
        jac_h_val = jac_h(x)
        
        # Mapping constraint matrices
        A_ineq = jac_g_val
        b_ineq = g_val
        
        A_eq = jac_h_val
        b_eq = h_val
        
        eq_error = jnp.linalg.norm(b_eq) if b_eq.size > 0 else 0.0
        ineq_error = jnp.linalg.norm(jnp.maximum(0.0, b_ineq)) if b_ineq.size > 0 else 0.0
        
        if i > 0 and eq_error < tol and ineq_error < tol and jnp.linalg.norm(grad_f_val) < tol:
            print(f"Converged successfully at iteration {i}!")
            break

        # Safely passing arguments; JAX now tracks N_steps by name explicitly
        _, d = fast_sppid_solver(
            d0=d0, grad_f_val=grad_f_val, hess_f_val=hess_f_val, 
            A_eq=A_eq, b_eq=b_eq, A_ineq=A_ineq, b_ineq=b_ineq,
            kp_eq=kp_eq, ki_eq=ki_eq, kd_eq=kd_eq, kp_in=kp_in, ki_in=ki_in, 
            N_steps=1000, dt=0.001
        )
        
        # BACKTRACKING LINE SEARCH (L1 MERIT FUNCTION)
        # ----------------------------------------------------------------------
        alpha = 1.0       
        beta = 0.5        # Contraction factor 
        c1 = 1e-4         # Armijo sufficient decrease parameter
        max_ls_iter = 20  # Maximum LSupdates
        
        # Dynamically set penalty parameter mu based on objective gradient
        mu = jnp.maximum(10.0, 2.0 * jnp.linalg.norm(grad_f_val))
        
        # Calculate current penalty-weighted constraint violations
        viol_eq_curr = jnp.sum(jnp.abs(h_val)) if h_val.size > 0 else 0.0
        viol_ineq_curr = jnp.sum(jnp.maximum(0.0, g_val)) if g_val.size > 0 else 0.0
        merit_curr = f_val + mu * (viol_eq_curr + viol_ineq_curr)
        
        # Directional derivative of the objective function
        df_d = jnp.dot(grad_f_val, d)
        
        for ls_iter in range(max_ls_iter):
            x_cand = x + alpha * d
            
            f_cand = f(x_cand)
            g_cand = g(x_cand)
            h_cand = h(x_cand)
            
            viol_eq_cand = jnp.sum(jnp.abs(h_cand)) if h_cand.size > 0 else 0.0
            viol_ineq_cand = jnp.sum(jnp.maximum(0.0, g_cand)) if g_cand.size > 0 else 0.0
            merit_cand = f_cand + mu * (viol_eq_cand + viol_ineq_cand)
            
            # Check the Armijo condition on the merit function
            if merit_cand <= merit_curr + c1 * alpha * jnp.minimum(0.0, df_d):
                break
                
            alpha *= beta
            if alpha < 1e-10:
                alpha = 1e-10  # Safeguard lower bound to avoid vanishing steps
                break
        # # ----------------------------------------------------------------------
        x = x + alpha * d
        d0 = d
        x_arr.append(x)
        print(f"Iter {i+1}: x = {x}, f(x) = {f_val:.4f}, Eq_Viol = {eq_error:.4f}, Ineq_Viol = {ineq_error:.4f}")
        
    return x_arr


#---------------------------SQP SOLUTION------------------
def objective(x):
    return x[0]**2 + x[1]**2 + 2*x[2]**2 + x[3]**2 - 5*x[0] - 5*x[1] - 21*x[2] + 7*x[3]

def objective_np(x):
    return x[0]**2 + x[1]**2 + 2*x[2]**2 + x[3]**2 - 5*x[0] - 5*x[1] - 21*x[2] + 7*x[3]

def ineq_constraint(x):
    cons1 = (x[0]**2 + x[1]**2 + x[2]**2 + x[3]**2 + x[0] - x[1] + x[2] - x[3] - 8)
    cons2 = (x[0]**2 + 2*x[1]**2 + x[2]**2 + 2*x[3]**2 - x[0] - x[3] - 10)
    cons3 = (2*x[0]**2 + x[1]**2 + x[2]**2 + 2*x[0] - x[1] - x[3] - 5)
    return jnp.array([cons1, cons2, cons3])

def ineq_constraint_np(x):
    cons1 = (x[0]**2 + x[1]**2 + x[2]**2 + x[3]**2 + x[0] - x[1] + x[2] - x[3] - 8)
    cons2 = (x[0]**2 + 2*x[1]**2 + x[2]**2 + 2*x[3]**2 - x[0] - x[3] - 10)
    cons3 = (2*x[0]**2 + x[1]**2 + x[2]**2 + 2*x[0] - x[1] - x[3] - 5)
    return jnp.array([cons1, cons2, cons3])


def eq_constraint(x):
    eq_const = x[0]**2+x[1]**2+x[2]**2+x[3]**2-40
    return jnp.array([eq_const])

def eq_constraint_np(x):
    eq_const = x[0]**2+x[1]**2+x[2]**2+x[3]**2-40
    return -np.array([eq_const])

def constraint1(x):
    return -(x[0]**2 + x[1]**2 + x[2]**2 + x[3]**2 + x[0] - x[1] + x[2] - x[3] - 8)

def constraint2(x):
    return -(x[0]**2 + 2*x[1]**2 + x[2]**2 + 2*x[3]**2 - x[0] - x[3] - 10) 

def constraint3(x):
    return -(2*x[0]**2 + x[1]**2 + x[2]**2 + 2*x[0] - x[1] - x[3] - 5)

if __name__ == '__main__':
    cons = [
        {'type': 'ineq', 'fun': ineq_constraint_np},
        {'type': 'eq', 'fun': eq_constraint_np},
    ]

    x0 = [1, 5.0, 5.0, 1.0]  # Initial guess
    x0_np = np.array(x0)  # Initial guess for NumPy
    xopt = minimize(objective_np, x0_np, constraints=cons, method='SLSQP').x
    xopt = np.array([0,1,2,-1])
    print(f"Optimal point from SciPy: {xopt}")
    x0_jnp = jnp.array(x0, dtype=jnp.float64)
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    df = pd.DataFrame()

    plt.figure(figsize=(8, 6))
    for j in range(3):
        Kp_i = 5*(j+1)
        Ki_i = 75*(j+1)
        x_arr = []
        for i in range(10):
            key = random.PRNGKey(i)
            x0  = jax.random.uniform(key,shape=(4,), minval=1.0, maxval=5.0)
            x0_jnp = jnp.array(x0, dtype=jnp.float64)
            x_traj = sqp_solver(x0 = x0_jnp, f = objective, h = None, g = ineq_constraint, 
                                kp_eq = 100*(j+1), ki_eq = 100*(j+1), kd_eq = 1, kp_in = Kp_i, ki_in = Ki_i, N= 200)
            x_traj_np = np.array(x_traj)
            x_arr.append(x_traj_np)
        x_arr = np.array(x_arr)
        x_arr = x_arr-xopt
        print(x_arr.shape)
        x_arr_n = np.linalg.norm(x_arr, axis=2)  # Compute norm across variables for each trajectory
        x_mean_traj = np.mean(x_arr_n, axis=0)
        x_min_traj = np.min(x_arr_n, axis=0)
        x_max_traj = np.max(x_arr_n, axis=0)
        df[f'Cost_Kp_{Kp_i}_Ki_{Ki_i}_MEAN'] = x_mean_traj
        df[f'Cost_Kp_{Kp_i}_Ki_{Ki_i}_MIN'] = x_min_traj
        df[f'Cost_Kp_{Kp_i}_Ki_{Ki_i}_MAX'] = x_max_traj
        print(f"Final point from SPPID: {x_traj_np[-1]}")
        print(f'Function value at final point: {objective(x_traj_np[-1])}')
        print(f'Constraint values at final point: {ineq_constraint(x_traj_np[-1])}')
        plt.semilogy(x_mean_traj, label=f'SPPID Distance to Optimum with Kp_i={Kp_i}, Ki_i={Ki_i}', color=colors[j])
        x_min_traj = np.log10(x_min_traj + 1e-16)
        x_max_traj = np.log10(x_max_traj + 1e-16) 
        plt.fill_between(range(len(x_mean_traj)), x_min_traj, x_max_traj, color=colors[j], alpha=0.2)
        plt.xlabel('Iteration')
        plt.ylabel('Distance to Optimal Point')
        plt.legend()
        plt.title('SPPID Distance to Optimal Point over Iterations')

    filename = f'SPPID_INEQUALITY_ROS_SUZUKI_WITH_LINE_SEARCH.csv'
    folder = "/home/rawan/HSGD/QP_Conv_Nonconv/results"
    if not os.path.exists(folder):
        os.makedirs(folder)

    df.to_csv(f'{folder}/{filename}', index=True, index_label='i')

    plt.show()