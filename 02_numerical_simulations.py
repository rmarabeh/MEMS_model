# # 02 | Numerical simulations and publication figures
#
# **Closed-Form Solutions of a Nonlinear Cubic Model for Electrostatically Actuated Microbeams Using $\lambda$-Symmetry Linearization Criteria**
#
# This notebook reproduces the latest Section 6, all six manuscript figures, Appendix B, and the additional linear-model difference column. It also exports a supplementary difference figure, making the almost overlapping curves easier to assess.
#
# **Run all cells from the package folder.** The notebook creates `data/` with full-precision CSV values and `figures/` with vector PDFs and PNG previews. The included `replot_figures.py` reads only CSV data, so you can change line styles, fonts, sizes and labels without recomputing any ODE solutions. The optional `--tiff` command exports 1000 dpi TIFF line art.
#
# The simulations use dimensionless displacement $x=q/g_s$ and time $s=\omega_0t$ for numerical integration; plots use either physical units or dimensionless units as in the manuscript. Errors are **maximum sampled displacement differences** in nm, not continuous-time bounds. All comparisons use the same DC operating point and initial conditions. The designed damping is not clipped when it is negative. No experimental data are used.

# ## 1. Physical parameters and equilibrium
#
# Calculate the modal mass, stiffness coefficients, stable lower equilibrium, biased gap and the compatible damping coefficients. All dimensional calculations use SI units. The supplied rounded modal constants are retained to reproduce the manuscript exactly.

"""Shared numerical model for Section 6. All dimensional parameters use SI units."""
from pathlib import Path
import pandas as pd
from IPython.display import display
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# Output directory for every computed table and plotted data series.
ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
P = ROOT / 'data'
P.mkdir(exist_ok=True)

# The companion plotting script is in the same folder as this notebook.
from replot_figures import replot_all


# Section 6.1 and Appendix A: geometry, material properties and modal coefficients.
L, bw, h, g0 = 210e-6, 100e-6, 1.5e-6, 1.18e-6
E, rho, eps = 169e9, 2330, 8.8541878128e-12
A = L*bw
m = rho*bw*h*L*.396478
omega1 = 4.730041**2*np.sqrt(E*bw*h**3/12/(rho*bw*h*L**4))
k1 = m*omega1**2
k3 = E*bw*h*4.877717**2/(2*L**3)
Vdc = 8.0


def params(voltage):
    # Solve the static equation on the lower equilibrium branch.
    B = eps*A*voltage**2/2
    ys = brentq(lambda y: k1*y+k3*y**3-B/(g0-y)**2, 0, g0/3, xtol=1e-19)
    gs = g0-ys
    # Effective restoring coefficients of the cubic model.
    A1 = k1+3*k3*ys**2-2*B/gs**3
    A2 = 3*k3*ys-3*B/gs**4
    A3 = k3-4*B/gs**5
    if A1 <= 0 or A3 <= 0:
        raise ValueError('Selected benchmark requires A1>0 and A3>0.')
    # Choose the negative c1 branch: A2<0 gives positive c0e.
    c1 = -3*np.sqrt(m*A3)
    c0e = 3*m*A2/c1
    c0 = c0e-c1*ys
    omega0 = np.sqrt(A1/m)
    return B,ys,gs,A1,A2,A3,c1,c0e,c0,omega0


B,ys,gs,A1,A2,A3,c1,c0e,c0,omega0 = params(Vdc)
# Dimensional coefficients in Section 4; no dimensionless aliases for a,d,K.
a = c0e/m
b = c1/m
d = b/3
K = A1/m
Delta = K-a*a/4
omega_d = np.sqrt(Delta)
# Dimensionless coefficients and sampled time used in Section 6.
gamma = a/omega0
delta = d*gs/omega0
T = np.linspace(0,65,3501)
t_seconds = T/omega0
initial_cases = [(0.025,0.0),(0.0,0.025),(0.025,0.025)]

# ## 2. Governing equations and analytical solution
#
# Define the dimensionless cubic, original electrostatic and linear equations, the DOP853 solver, and the explicit analytical formula. The event detects electrode contact. The quotient denominator must remain nonzero; sampled checks do not prove global regularity.

def solve(fun,ini,t=T):
    # Numerical integration of a dimensionless first-order system.
    # The contact event prevents continuation through the singular electrode gap.
    def contact(s,Y): return 1-Y[0]
    contact.terminal = True
    contact.direction = -1
    sol = solve_ivp(fun,(t[0],t[-1]),ini,t_eval=t,method='DOP853',
                    rtol=2e-12,atol=2e-14,max_step=.15,events=contact)
    if not sol.success or len(sol.t)!=len(t):
        raise RuntimeError('Integration failed or terminated before final time: '+sol.message)
    if np.any(sol.y[0]>=1):
        raise RuntimeError('Contact detected at sampled points')
    return sol.y


def cubic(s,Y):
    x,v = Y
    return [v,-(gamma+3*delta*x)*v-x-gamma*delta*x*x-delta*delta*x**3]


def full(s,Y):
    # Untruncated electrostatic force, with the same ideal affine damping.
    x,v = Y
    y = ys+gs*x
    return [v,-(gamma+3*delta*x)*v-(k1*y+k3*y**3-B/(g0-y)**2)/(A1*gs)]


def linear(s,Y):
    x,v = Y
    return [v,-gamma*v-x]


def closed_form(t,q0,v0,a,d,K,ys=0.0):
    """All three constant-K>0 regimes; t in seconds, q0 in m, v0 in m/s.
    Returns q, y, H, Z, Z_prime. No quadrature or nonlinear ODE integration.
    H must remain nonzero on the connected interval of interest.
    """
    if K<=0: raise ValueError('This constant-stiffness formula assumes K>0.')
    t=np.asarray(t,dtype=float)
    p0=v0+d*q0*q0
    D=K-a*a/4
    # Define f,g so that f'=-D*g and g'=f, including the critical limit.
    if D>0:
        beta=np.sqrt(D); f=np.cos(beta*t); g=np.sin(beta*t)/beta
    elif D<0:
        beta=np.sqrt(-D); f=np.cosh(beta*t); g=np.sinh(beta*t)/beta
    else:
        f=np.ones_like(t); g=t
    E=np.exp(-a*t/2)
    Z=E*(q0*f+(p0+a*q0/2)*g)
    Zp=E*(p0*f-(K*q0+a*p0/2)*g)
    # Explicit H from the companion equation; no derivatives or integrals needed.
    H=1+d/K*((p0+a*q0)-E*((p0+a*q0)*f+(a*p0/2+(a*a/2-K)*q0)*g))
    if np.any(H<=0):
        raise ValueError('Nonpositive sampled denominator; solution is not certified beyond a pole.')
    q=Z/H
    return q,ys+q,H,Z,Zp


def exact(s,x0,v0):
    # Same formula, evaluated in the dimensionless variables (K=1).
    x,_,H,_,_=closed_form(s,x0,v0,gamma,delta,1.0)
    return x,H


def case_coefficients(x0,v0):
    """Coefficients of Section 6.3; time in microseconds and q,y in nm."""
    q0=x0*gs; vel=v0*gs*omega0
    p0=vel+d*q0*q0
    N=q0*1e9
    M=(p0+a*q0/2)/omega_d*1e9
    C=-d/K*(p0+a*q0)
    D=-d/K*(a*p0/2+(a*a/2-K)*q0)/omega_d
    return q0,vel,p0,N,M,C,D


def explicit_case(t_us,x0,v0):
    # Directly evaluate the numerical expressions in Section 6.3.
    _,_,_,N,M,C,D=case_coefficients(x0,v0)
    theta=np.asarray(t_us,dtype=float)
    E=np.exp(-a*1e-6*theta/2)
    c=np.cos(omega_d*1e-6*theta); s=np.sin(omega_d*1e-6*theta)
    H=1+C*(E*c-1)+D*E*s
    if np.any(H<=0): raise ValueError('Nonpositive sampled denominator.')
    q_nm=E*(N*c+M*s)/H
    return q_nm,ys*1e9+q_nm,H

# ## 3. Section 6.1–6.2: Numerical parameter tables
#
# Export the geometry, dimensional coefficients and normalized coefficients. Check equilibrium and compatibility before performing simulations.

# Sections 6.1–6.2 — Benchmark parameters and compatible damping
from IPython.display import display
import pandas as pd

# Calculate the two sets of parameters from the geometry and DC voltage.
rows=[('L (m)',L),('bw (m)',bw),('h (m)',h),('g0 (m)',g0),('A (m^2)',A),
      ('E (Pa)',E),('rho (kg/m^3)',rho),('epsilon (F/m)',eps),('Vdc (V)',Vdc),
      ('m (kg)',m),('k1 (N/m)',k1),('k3 (N/m^3)',k3),('f1 (kHz)',omega1/(2*np.pi*1e3)),
      ('ys (nm)',ys*1e9),('gs (um)',gs*1e6),('A1 (N/m)',A1),('A2 (N/m^2)',A2),
      ('A3 (N/m^3)',A3),('c1 (N s/m^2)',c1),('c0 (N s/m)',c0),('c0e (N s/m)',c0e),
      ('omega0 (rad/s)',omega0),('Qe',1/gamma),('zero damping y (nm)',-c0/c1*1e9),
      ('zero damping x',-gamma/(3*delta))]
table=pd.DataFrame(rows,columns=['Quantity','Value'])
display(table); table.to_csv(P/'parameters.csv',index=False)
assert A1>0 and c0e>0
assert np.isclose(A2,c0e*c1/(3*m)) and np.isclose(A3,c1*c1/(9*m))
assert abs(k1*ys+k3*ys**3-B/gs**2)<1e-15

# Substitute the computed physical coefficients into the normalized ODE.
normalized=pd.DataFrame([('a (1/s)',a),('b (1/(m s))',b),('d (1/(m s))',d),
    ('K (1/s^2)',K),('a*d (1/(m s^2))',a*d),('d^2 (1/(m^2 s^2))',d*d),
    ('omega_d (rad/s)',omega_d),('gamma',gamma),('delta',delta)],columns=['Quantity','Value'])
display(normalized); normalized.to_csv(P/'normalized_coefficients.csv',index=False)
print(f"q'' + ({a:.8e} {3*d:+.8e} q) q' + {K:.8e} q {a*d:+.8e} q^2 + {d*d:.8e} q^3 = 0")

# ## 4. Section 6.3: Explicit analytical formulas
#
# Calculate the coefficients of the numerical formulas for all three initial conditions. Check the dimensional and dimensionless expressions against one another, and verify the initial conditions.

# Section 6.3 — Explicit analytical formulas for q(t) and y(t)
from IPython.display import display
import pandas as pd

# Use microseconds for time and nanometres for displacement in the reported formula.
print(f'E(theta) = exp(-{a*1e-6/2:.12f} theta)')
print(f'C(theta) = cos({omega_d*1e-6:.12f} theta)')
print(f'S(theta) = sin({omega_d*1e-6:.12f} theta)')
print(f'y_s = {ys*1e9:.12f} nm')
rows=[]
for i,(x0,v0) in enumerate(initial_cases,1):
    q0,vel,p0,N,M,R,S=case_coefficients(x0,v0)
    rows.append([i,x0,v0,q0*1e9,vel,p0,N,M,R,S])
    print(f'Case {i}: H = 1 + ({R:.10g})*(E*C(theta)-1) + ({S:.10g})*E*S(theta)')
    print(f'  q(t) = E*({N:.10g}*C(theta) + {M:.10g}*S(theta))/H nm')
    print(f'  y(t) = {ys*1e9:.10g} nm + q(t)')
    # Check the dimensional formula independently against the dimensionless one.
    q_nm,y_nm,H=explicit_case(t_seconds*1e6,x0,v0)
    q_si,y_si,H_si,Z,Zp=closed_form(t_seconds,q0,vel,a,d,K,ys)
    ex,H_dimless=exact(T,x0,v0)
    np.testing.assert_allclose(q_nm,q_si*1e9,atol=1e-10,rtol=1e-12)
    np.testing.assert_allclose(y_nm,y_si*1e9,atol=1e-10,rtol=1e-12)
    np.testing.assert_allclose(q_nm,ex*gs*1e9,atol=1e-10,rtol=1e-12)
    np.testing.assert_allclose(H,H_dimless,atol=1e-13,rtol=1e-12)
    # Confirm the initial displacement and velocity using q'=Z'/H-d*q^2.
    assert abs(q_si[0]-q0)<1e-20
    assert abs(Zp[0]/H_si[0]-d*q_si[0]**2-vel)<1e-14
    pd.DataFrame({'t_seconds':t_seconds,'q_nm':q_nm,'y_nm':y_nm,'H':H}).to_csv(P/f'case{i}_analytical.csv',index=False)

table=pd.DataFrame(rows,columns=['Case','x0','x_s0','q0_nm','v0_m_s','p0_m_s','N_nm','M_nm','R','S'])
display(table); table.to_csv(P/'explicit_case_coefficients.csv',index=False)
print('All dimensional, dimensionless and explicit numerical expressions agree.')

# ## 5. Section 6.4: Four solutions for the three initial conditions
#
# Evaluate the exact cubic, numerical cubic, full electrostatic and linear solutions at the same 3501 sampled times. Export each response in both dimensional and dimensionless coordinates, as well as the signed difference from the exact cubic solution. The maximum absolute values are the entries of the comparison table.

# Numerical comparison at the original three initial conditions.
case_rows = []
case_curves = []
for i, (x0, v0) in enumerate(initial_cases, 1):
    # q_nm is the directly evaluated explicit formula in Section 6.3.
    q_nm, y_nm, H = explicit_case(t_seconds*1e6, x0, v0)
    ex = q_nm/(gs*1e9)
    # The three independent integrations use the same dimensionless initial data.
    num_x = solve(cubic, [x0,v0])[0]
    full_x = solve(full, [x0,v0])[0]
    lin_x = solve(linear, [x0,v0])[0]
    # Convert the three signed differences to nm before taking maxima.
    num_err = (num_x-ex)*gs*1e9
    full_err = (full_x-ex)*gs*1e9
    lin_err = (lin_x-ex)*gs*1e9
    case_rows.append([i, np.max(np.abs(ex)), np.max(np.abs(num_err)),
                      np.max(np.abs(full_err)), np.max(np.abs(lin_err)), np.min(H)])
    assert np.max(np.abs(num_err)) < 1e-7
    # Data for Figure 2, the supplementary difference plot and later replotting.
    case_curves.append(pd.DataFrame({'case':i, 's':T, 'time_s':t_seconds,
        'time_us':t_seconds*1e6, 'exact_x':ex, 'numerical_x':num_x,
        'full_x':full_x, 'linear_x':lin_x, 'exact_q_nm':q_nm,
        'numerical_q_nm':num_x*gs*1e9, 'full_q_nm':full_x*gs*1e9,
        'linear_q_nm':lin_x*gs*1e9, 'exact_y_nm':y_nm,
        'numerical_y_nm':ys*1e9+num_x*gs*1e9,
        'full_y_nm':ys*1e9+full_x*gs*1e9, 'linear_y_nm':ys*1e9+lin_x*gs*1e9,
        'numerical_error_signed_nm':num_err, 'full_error_signed_nm':full_err,
        'linear_error_signed_nm':lin_err, 'H':H}))

case_table = pd.DataFrame(case_rows,columns=['Case','max_abs_x','numerical_cubic_nm',
    'full_force_nm','linear_model_nm','min_H'])
case_table.to_csv(P/'table3.csv',index=False)
pd.concat(case_curves,ignore_index=True).to_csv(P/'dc_cases_curves.csv',index=False)
display(case_table)

# ## 6. Section 6.5: Effect of oscillation amplitude
#
# The relative force error is $5x^4-4x^5$ for $|x|<1$. It is not the displacement error. We export its plotted values and compare the exact cubic and full electrostatic solutions for the original 17 amplitudes, all with zero initial velocity.

# Figure 3: exact normalized electrostatic force and its Taylor approximation.
force_x = np.linspace(-.5,.5,501)
force_exact = 1/(1-force_x)**2
force_cubic = 1+2*force_x+3*force_x**2+4*force_x**3
force_error_percent = 100*(5*force_x**4-4*force_x**5)
np.testing.assert_allclose(force_error_percent,100*np.abs(force_exact-force_cubic)/force_exact,atol=1e-12)
pd.DataFrame({'x':force_x,'normalized_exact_force':force_exact,
    'normalized_cubic_force':force_cubic,'relative_error_percent':force_error_percent}).to_csv(P/'force_error.csv',index=False)

# Figure 4: compare displacements as the initial amplitude increases.
amplitude_rows = []
amplitude_curves = []
for e in np.linspace(.005,.085,17):
    ex,H = exact(T,e,0)
    fu = solve(full,[e,0])[0]
    err = (fu-ex)*gs*1e9
    amplitude_rows.append([e,np.max(np.abs(ex)),np.max(np.abs(err)),np.min(H)])
    # Preserve each entire trajectory, not just the maxima plotted in Figure 4.
    amplitude_curves.append(pd.DataFrame({'initial_x':e,'s':T,'time_s':t_seconds,
        'exact_x':ex,'full_x':fu,'exact_q_nm':ex*gs*1e9,'full_q_nm':fu*gs*1e9,
        'full_error_signed_nm':err,'H':H}))
amplitude_table = pd.DataFrame(amplitude_rows,columns=['initial_x','max_abs_x','error_nm','min_H'])
amplitude_table.to_csv(P/'amplitude.csv',index=False)
pd.concat(amplitude_curves,ignore_index=True).to_csv(P/'amplitude_sweep_curves.csv',index=False)
display(amplitude_table)

# ## 7. Section 6.6: Larger-amplitude and perturbation benchmarks
#
# Use the shortened derivation from the revised manuscript: expand the exact quotient in powers of the initial amplitude. Compare the exact cubic solution with the untruncated electrostatic model, the linear response, and second- and third-order perturbation approximations. Initial amplitudes above $-\gamma/(3\delta)$ require the assumed active damping design. The code retains the original damping law without clipping.

# U and V solve the homogeneous companion equation with initial pairs
# (1,0) and (0,delta), respectively. No numerical quadrature is necessary.
beta = np.sqrt(1-gamma**2/4)
U = np.exp(-gamma*T/2)*(np.cos(beta*T)+gamma/(2*beta)*np.sin(beta*T))
V = delta*np.exp(-gamma*T/2)*np.sin(beta*T)/beta
Up = -np.exp(-gamma*T/2)*np.sin(beta*T)/beta
Vp = delta*np.exp(-gamma*T/2)*(np.cos(beta*T)-gamma/(2*beta)*np.sin(beta*T))
# P(s) and R(s) are the scaled integrals in Section 6.6.
P1 = delta*(gamma-Up-gamma*U)
R = delta*(delta-Vp-gamma*V)
u1 = U
u2 = V-U*P1
u3 = U*(P1**2-R)-V*P1
threshold = -gamma/(3*delta)
large_rows = []
large_curves = []
for e in [.085,.1,.2,.3]:
    ex,H = exact(T,e,0)
    fu = solve(full,[e,0])[0]
    nu = solve(cubic,[e,0])[0]
    p1 = e*u1
    p2 = p1+e**2*u2
    p3 = p2+e**3*u3
    # Confirm that the quotient used for the perturbation expansion is exact.
    np.testing.assert_allclose((e*U+e**2*V)/(1+e*P1+e**2*R),ex,rtol=1e-11,atol=1e-13)
    err = lambda z: np.max(np.abs(ex-z))*gs*1e9
    large_rows.append([e,err(fu),err(p1),err(p2),err(p3),np.min(H),err(nu),np.min(gamma+3*delta*fu)])
    assert err(nu)<1e-7
    # Each curve plotted in Figure 5 is saved at all 3501 sample points.
    row = {'initial_x':e,'s':T,'time_s':t_seconds,'time_us':t_seconds*1e6,
           'H':H,'zero_damping_x':threshold,'full_dimensionless_damping':gamma+3*delta*fu}
    for name,series in [('exact',ex),('full',fu),('numerical',nu),('linear',p1),('order2',p2),('order3',p3)]:
        row[f'{name}_x']=series
        row[f'{name}_q_nm']=series*gs*1e9
        if name!='exact': row[f'{name}_error_signed_nm']=(series-ex)*gs*1e9
    large_curves.append(pd.DataFrame(row))
large_table = pd.DataFrame(large_rows,columns=['e','full_force_nm','linear_nm','order2_nm','order3_nm',
    'min_H','numerical_cubic_nm','min_full_damping'])
large_table.to_csv(P/'table4.csv',index=False)
pd.concat(large_curves,ignore_index=True).to_csv(P/'large_amplitude_curves.csv',index=False)
pd.DataFrame({'s':T,'U':U,'V':V,'P':P1,'R':R,'u1':u1,'u2':u2,'u3':u3}).to_csv(P/'perturbation_coefficients.csv',index=False)
display(large_table)

# ## 8. Appendix B: Compatible damping and schematic coordinates
#
# Export the affine damping law and its energy interpretation. The schematic coordinates are illustrative drawing geometry, not measurements.

# Figure 6: the compatible damping coefficient c(y)=c0+c1*y.
y_grid = np.linspace(0,220e-9,300)
damping_values = c0+c1*y_grid
pd.DataFrame({'y_m':y_grid,'y_nm':y_grid*1e9,
    'damping_Ns_per_m':damping_values,'damping_micro_Ns_per_m':damping_values*1e6}).to_csv(P/'damping.csv',index=False)

# Figure 1: illustrative normalized drawing coordinates (not to scale).
position = np.linspace(1.2,8.8,181)
pd.DataFrame({'position':position,'undeflected':np.full_like(position,4.5),
    'deflected':4.5-.9*np.sin(np.pi*(position-1.2)/7.6)**2}).to_csv(P/'schematic_coordinates.csv',index=False)
print(f'Zero damping: y={-c0/c1*1e9:.6f} nm; q/gs={threshold:.8f}')

# ## 9. Optional validation of the time-dependent stiffness extension
#
# Section 5 is theoretical, with no dedicated numerical case in the main paper. As a supplementary numerical check, use an illustrative modulation $K(t)=\omega_0^2[1+0.1\cos(1.5\omega_0t)]$ and compare the companion quotient with direct nonlinear integration. These values are newly selected solely for a reproducibility check, not device-specific results.

# Supplementary check: numerical companion equation and quotient for variable K.
eta,nu_ratio = .1,1.5
x0,v0 = initial_cases[2]
# In dimensionless variables: Z(0)=x0, Z_s(0)=v0+delta*x0**2, H_s=delta*Z.
def companion_variable(s,Y):
    Z,Zs,H = Y
    return [Zs,-gamma*Zs-(1+eta*np.cos(nu_ratio*s))*Z,delta*Z]

def cubic_variable(s,Y):
    x,v = Y
    return [v,-(gamma+3*delta*x)*v-(1+eta*np.cos(nu_ratio*s))*x-gamma*delta*x**2-delta**2*x**3]

sol = solve_ivp(companion_variable,(T[0],T[-1]),[x0,v0+delta*x0**2,1],t_eval=T,
    method='DOP853',rtol=2e-12,atol=2e-14,max_step=.15)
assert sol.success and len(sol.t)==len(T)
Z,Zs,H = sol.y
assert np.all(H>0)
q_variable = Z/H
q_direct = solve(cubic_variable,[x0,v0])[0]
variable_difference = np.max(np.abs(q_variable-q_direct))*gs*1e9
assert variable_difference < 1e-7
pd.DataFrame({'s':T,'time_s':t_seconds,'K_over_K0':1+eta*np.cos(nu_ratio*T),
    'companion_Z':Z,'H':H,'quotient_x':q_variable,'direct_x':q_direct,
    'difference_nm':(q_direct-q_variable)*gs*1e9}).to_csv(P/'supplementary_variable_stiffness.csv',index=False)
print(f'Illustrative variable-stiffness maximum sampled difference: {variable_difference:.3e} nm')

# ## 10. Regenerate publication figures
#
# The plotting module reads the saved CSV data. Set `show=True` to display every figure inside the notebook. The script can also be executed independently without solving an ODE. Vector PDF files are the recommended submission versions; PNGs are previews.

# Generate all six manuscript figures and the supplementary signed-difference plot.
# For optional 1000 dpi TIFF files, change tiff=False to tiff=True.
replot_all(tiff=False,show=True)
print('Figure generation complete.')

# ## 11. Final numerical verification and data inventory

# Verify the published rounded results and the newly added linear comparison.
np.testing.assert_allclose(case_table.linear_model_nm,[.409680,.386818,.615855],atol=5e-7,rtol=0)
np.testing.assert_allclose(case_table.full_force_nm,[5.14e-5,6.44e-5,3.60e-4],rtol=.002,atol=1e-9)
np.testing.assert_allclose(large_table.linear_nm,[4.794,6.655,27.108,61.956],atol=.0006,rtol=0)
np.testing.assert_allclose(large_table.full_force_nm,[.00740,.01446,.26496,1.56149],atol=.000006,rtol=0)
np.testing.assert_allclose(large_table.order3_nm,[.0157,.0300,.483,2.444],atol=.0006,rtol=0)
# All CSV files are plain UTF-8 text with header names and no index column.
for path in sorted(P.glob('*.csv')):
    print(f'{path.name:40s} {len(pd.read_csv(path)):>7,d} rows')
print('All numerical verification checks passed.')
