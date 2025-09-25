from base64 import b16encode
from re import split
import numpy as np
import cvxpy as cp

def calc_Jacobian(x, u, param):

    L_f = param["L_f"]
    L_r = param["L_r"]
    dt   = param["h"]

    psi = x[2]
    v   = x[3]
    delta = u[1]
    a   = u[0]
    
    # Jacobian of the system dynamics
    A = np.zeros((4, 4))
    B = np.zeros((4, 2))

    #############################################################################
    #                    TODO: Implement your code here                         #
    #############################################################################

    A = np.array([
    [1, 0, -dt * v * np.sin(psi + np.arctan((L_r * np.arctan(delta)) / (L_f + L_r))), 
        dt * np.cos(psi + np.arctan((L_r * np.arctan(delta)) / (L_f + L_r)))],
    [0, 1, dt * v * np.cos(psi + np.arctan((L_r * np.arctan(delta)) / (L_f + L_r))),
        dt * np.sin(psi + np.arctan((L_r * np.arctan(delta)) / (L_f + L_r)))],
    [0, 0, 1, (dt * np.arctan(delta)) / ((((L_r**2) * (np.arctan(delta))**2) / (L_f + L_r)**2) + 1)**0.5 * (L_f + L_r)],
    [0, 0, 0, 1]
    ])
    B = np.array([
    [0, -(dt * L_r * v * np.sin(psi + np.arctan((L_r * np.arctan(delta)) / (L_f + L_r)))) /
        ((delta**2 + 1) * ((L_r**2) * (np.arctan(delta))**2 / (L_f + L_r)**2 + 1) * (L_f + L_r))],
    [0, (dt * L_r * v * np.cos(psi + np.arctan((L_r * np.arctan(delta)) / (L_f + L_r)))) /
        ((delta**2 + 1) * ((L_r**2) * (np.arctan(delta))**2 / (L_f + L_r)**2 + 1) * (L_f + L_r))],
    [0, (dt * v) / ((delta**2 + 1) * ((L_r**2) * (np.arctan(delta))**2 / (L_f + L_r)**2 + 1)**(3/2) * (L_f + L_r))],
    [dt, 0]
    ])

    #############################################################################
    #                            END OF YOUR CODE                               #
    #############################################################################

    return [A, B]

def LQR_Controller(x_bar, u_bar, x0, param):
    #X_ BAR 10 BY 4  track
    #u_bar 10 by 2 
    
    len_state = x_bar.shape[0] ## row of x_bar 21
    len_ctrl  = u_bar.shape[0] ## row of u_bar 20
    dim_state = x_bar.shape[1]## column of x_bar 4
    dim_ctrl  = u_bar.shape[1]## column of u_bar 2

    n_u = len_ctrl * dim_ctrl ## u_bar row * u_bar col
    n_x = len_state * dim_state ## x_bar row * x_bar col
    n_var = n_u + n_x # the new variable
    
    n_eq  = dim_state * len_ctrl # dynamics # number of eqns 80
    n_ieq = dim_ctrl * len_ctrl  # input constraints # number of inequality
    #print(n_ieq) 40
    
    #############################################################################
    #                    TODO: Implement your code here                         #
    #############################################################################
    A_matrices = []
    B_matrices = []
    ## preview = len_ctrl
    for i in range(len_ctrl):
      jacobian = calc_Jacobian(x_bar[i], u_bar[i], param)
      A_matrices.append(jacobian[0])
      B_matrices.append(jacobian[1])
    A_con = np.concatenate(A_matrices, axis=0)
    B_con = np.concatenate(B_matrices, axis=0)
    split_A = A_con.reshape(-1, 4, 4)
    split_B = B_con.reshape(-1, 4, 2)
    
    # define the parameters
    Q = np.eye(4)  * 100 #100
    R = np.eye(2)  * 20 #1 
    Pt = np.eye(4) * 10000 #10000
    
    # define the cost function
    P = np.zeros((n_var, n_var))
    q = np.zeros((n_var, 1))

    q = 0*q
    for k in range(len_ctrl):
        P[k * dim_state:(k+1) * dim_state, k * dim_state:(k+1) * dim_state] = Q
        P[n_x + k * dim_ctrl:n_x + (k+1) * dim_ctrl, n_x + k * dim_ctrl:n_x + (k+1) * dim_ctrl] = R
    P[n_x - dim_state:n_x, n_x - dim_state:n_x] = Pt
    #print(q.shape)
    A = np.zeros((n_eq+dim_state,n_var))
    b = np.zeros((n_eq+dim_state,1))
    for k in range(len_ctrl):
      A_k = split_A[k]  # Select the k-th A matrix (4x4)
      B_k = split_B[k]  # Select the k-th B matrix (4x2)
      A[k * dim_state:(k+1) * dim_state,      k * dim_state:(k+1) * dim_state]       = A_k
      A[k * dim_state:(k+1) * dim_state,  (k+1) * dim_state:(k+2) * dim_state]       = -np.eye(dim_state)
      A[k * dim_state:(k+1) * dim_state,  n_x+k * dim_ctrl:n_x+ (k+1) * dim_ctrl]  = B_k
    
    b[-dim_state:, 0] = x0-x_bar[0,:] # b.shape 84 by 1

    # print(A[:8, :8])
    A[dim_state * len_ctrl:dim_state * (len_ctrl + 1), 0:dim_state] = np.eye(dim_state)
    
    #Define and solve the CVXPY problem.
    x = cp.Variable(n_var)
    cost = cp.Minimize(cp.quad_form(x,P))
    prob = cp.Problem(cost, [A @ x == np.squeeze(b)])
    prob.solve(verbose=False, max_iter = 10000)

    #############################################################################
    #                            END OF YOUR CODE                               #
    #############################################################################

    u_act = x.value[n_x:n_x + dim_ctrl] + u_bar[0, :]
    return u_act

def CMPC_Controller(x_bar, u_bar, x0, param):
    len_state = x_bar.shape[0]
    len_ctrl  = u_bar.shape[0]
    dim_state = x_bar.shape[1]
    dim_ctrl  = u_bar.shape[1]
    
    n_u = len_ctrl * dim_ctrl
    n_x = len_state * dim_state
    n_var = n_u + n_x

    n_eq  = dim_state * len_ctrl # dynamics
    n_ieq = dim_ctrl * len_ctrl # input constraints

    a_limit = param["a_lim"]
    delta_limit = param["delta_lim"]

    
    #############################################################################
    #                    TODO: Implement your code here                         #
    #############################################################################
    A_matrices = []
    B_matrices = []
    ## preview = len_ctrl
    for i in range(len_ctrl):
      jacobian = calc_Jacobian(x_bar[i], u_bar[i], param)
      A_matrices.append(jacobian[0])
      B_matrices.append(jacobian[1])
    A_con = np.concatenate(A_matrices, axis=0)
    B_con = np.concatenate(B_matrices, axis=0)
    split_A = A_con.reshape(-1, 4, 4)
    split_B = B_con.reshape(-1, 4, 2)
    # define the parameters
    Q = np.eye(4)  * 100
    R = np.eye(2)  * 1
    Pt = np.eye(4) * 10000
    
    # define the cost function
    P = np.zeros((n_var, n_var))
    q = np.zeros((n_var, 1))

    q = 0*q
    for k in range(len_ctrl):
        P[k * dim_state:(k+1) * dim_state, k * dim_state:(k+1) * dim_state] = Q
        P[n_x + k * dim_ctrl:n_x + (k+1) * dim_ctrl, n_x + k * dim_ctrl:n_x + (k+1) * dim_ctrl] = R
    P[n_x - dim_state:n_x, n_x - dim_state:n_x] = Pt
    
    # define the constraints
    A = np.zeros((n_eq+dim_state,n_var))
    b = np.zeros((n_eq+dim_state,1))
    for k in range(len_ctrl):
      A_k = split_A[k]  # Select the k-th A matrix (4x4)
      B_k = split_B[k]  # Select the k-th B matrix (4x2)
      A[k * dim_state:(k+1) * dim_state,      k * dim_state:(k+1) * dim_state]       = A_k
      A[k * dim_state:(k+1) * dim_state,  (k+1) * dim_state:(k+2) * dim_state]       = -np.eye(dim_state)
      A[k * dim_state:(k+1) * dim_state,  n_x+k * dim_ctrl:n_x+ (k+1) * dim_ctrl]  = B_k
    
    b[-dim_state:, 0] = x0-x_bar[0,:] # b.shape 84 by 1

    # print(A[:8, :8])
    A[dim_state * len_ctrl:dim_state * (len_ctrl + 1), 0:dim_state] = np.eye(dim_state)
    
    # G = ...
    # ub = ...
    # lb = ...

    # Define and solve the CVXPY problem.
    x = cp.Variable(n_var)
    
    cost = cp.Minimize(cp.quad_form(x,P))
  
    constraints = []
    constraints += [A @ x == np.squeeze(b)]
    u_max = np.array([a_limit[1], delta_limit[1]])
    u_min = np.array([a_limit[0], delta_limit[0]])
    
    delta_u = x[n_x:]
    
    for k in range(len_ctrl):
      constraints += [delta_u[k*dim_ctrl:(k+1)*dim_ctrl].T >= u_min - u_bar[k,:]]
      constraints += [delta_u[k*dim_ctrl:(k+1)*dim_ctrl].T <= u_max - u_bar[k,:]]
    
    #a_limit = param["a_lim"] u[0] [-10,4]
    #delta_limit = param["delta_lim"] u[1] [-0.8 0.8]
    
    prob = cp.Problem(cost, constraints)
    prob.solve(verbose=False, max_iter = 100000)
    
    #print(a_limit)
    #print(delta_limit)
    #############################################################################
    #                            END OF YOUR CODE                               #
    #############################################################################
    
    u_act = x.value[n_x:n_x + dim_ctrl] + u_bar[0, :]
    return u_act