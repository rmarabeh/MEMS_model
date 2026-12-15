# # 01 | Symbolic derivations and mathematical verification
#
# **Closed-Form Solutions of a Nonlinear Cubic Model for Electrostatically Actuated Microbeams Using $\lambda$-Symmetry Linearization Criteria**
#
# This notebook collects the mathematical derivations in Sections 2–6 and Appendices A–B. It uses SymPy for exact symbolic differentiation, algebra, series expansions and verification. It is independent of the numerical notebook.
#
# **How to use:** Run all cells from top to bottom. Each section defines its own symbols. Assertions test the mathematical identities; a zero residual verifies an identity. A symbol such as $K(t)$ denotes a smooth function, whereas $a$ and $d$ are constants. Local point transformations require $q\ne0$; the quotient representation extends through zero displacement when its denominator is nonzero.
#
# All equations use the latest manuscript notation. In particular, the canonical $\lambda$ is $-F_3\dot q^2-(F_2-w)\dot q-r$. The code retains only the corrected convention in the derivation; the former sign is checked separately as a diagnostic.

# ## 2. Model and Taylor expansion
#
# Derive the shifted cubic model, using the DC equilibrium equation to eliminate the constant term. The Taylor truncation concerns only the electrostatic force.

#Import SymPy and define the parameters
import sympy as sp
from IPython.display import display
sp.init_printing()

t = sp.symbols('t', real=True)
q, ys = sp.symbols('q y_s', real=True)
g0, gs, m = sp.symbols('g_0 g_s m', positive=True)
c0, c1, k1, k3 = sp.symbols('c_0 c_1 k_1 k_3', real=True)
eps, A = sp.symbols('epsilon A', positive=True)
Vdc = sp.symbols('V_{dc}', real=True)
Q = sp.Function('q')(t)
y = sp.Function('y')(t)
c0e, A1, A2, A3 = sp.symbols('c_{0e} A_1 A_2 A_3')
P = eps*A*Vdc**2/2

# Display the mass symbol.
display(m)

original = m*sp.diff(y,t,2)+(c0+c1*y)*sp.diff(y,t)+k1*y+k3*y**3-P/(g0-y)**2
#creates a symbolic mathematical equation by setting the expression original equal to zero.
display(sp.Eq(original,0))


static = k1*ys+k3*ys**3-P/gs**2
display(sp.Eq(static,0))

display(sp.Eq(sp.diff(y,t),sp.diff(ys+Q,t)))
display(sp.Eq(sp.diff(y,t,2),sp.diff(ys+Q,t,2)))#calculates the second derivative of the expression ys + Q with respect to t.
shifted = original.subs(y,ys+Q).doit().subs(g0,gs+ys)
display(sp.Eq(shifted,0))

f = 1/(gs-q)**2
terms = []
for j in range(4):
    derivative = sp.diff(f,q,j)
    at_zero = derivative.subs(q,0)
    term = at_zero*q**j/sp.factorial(j)
    print(f'Order {j}: derivative, value at zero, Taylor term')
    display(derivative,at_zero,term)
    terms.append(term)
f3 = sp.Add(*terms)
display(sp.Eq(f, f3 + sp.Order(q**4,(q,0))))
assert sp.simplify(f3-sp.series(f,q,0,4).removeO()) == 0

# Dimensionless form used in the paper
x = sp.symbols('x',real=True)
display(sp.Eq(1/(1-x)**2,sp.series(1/(1-x)**2,x,0,4)))
# Multiply by electrostatic prefactor
Fe3 = sp.expand(P*f3)
display(Fe3)

Fm = sp.expand(k1*(ys+q)+k3*(ys+q)**3)
damping = sp.expand(c0+c1*(ys+q))
display(sp.collect(Fm,q),sp.collect(damping,q))
net = sp.Poly(Fm-Fe3,q)
display(net.as_expr())

constant = net.nth(0)
assert sp.simplify(constant-static)==0
display(sp.Eq(constant,0))
coeffs = {c0e:damping.subs(q,0), A1:net.nth(1), A2:net.nth(2), A3:net.nth(3)}
for symbol, value in coeffs.items():
    display(sp.Eq(symbol,value))

reduced = m*sp.diff(Q,t,2)+(c0e+c1*Q)*sp.diff(Q,t)+A1*Q+A2*Q**2+A3*Q**3
display(sp.Eq(reduced,0))
# Verify that the assembled equation equals the shifted, truncated model
shifted_truncated = shifted.subs(P/(gs-Q)**2,P*f3.subs(q,Q))
residual = sp.simplify(shifted_truncated-reduced.subs(coeffs)-static)
assert residual == 0
print('Symbolic verification residual:',residual)

for symbol,value in coeffs.items():
    print(sp.latex(sp.Eq(symbol,value)))
print(sp.latex(sp.Eq(reduced,0)))

# ## 3. General point-linearization criteria
#
# Verify the two Lie–Tressé conditions from compatibility of the auxiliary equations, the canonical symmetry, and the chain-rule identity behind the transformation PDEs.

import sympy as sp
from IPython.display import display
sp.init_printing()
t, q, v = sp.symbols('t q v', real=True)

# Define the coefficient functions and auxiliary functions of t and q.
F3,F2,F1,F,w,r,S = [sp.Function(name)(t,q) for name in ('F_3','F_2','F_1','F','w','r','S')]
f = -F3*v**3-F2*v**2-F1*v-F
# diff(expression, variable, order) computes a partial derivative.
T1 = sp.diff(F1,q,2)-2*sp.diff(F2,t,q)+3*sp.diff(F3,t,2)-3*sp.diff(F1,t)*F3-3*F1*sp.diff(F3,t)+6*sp.diff(F,q)*F3+3*F*sp.diff(F3,q)-F2*sp.diff(F1,q)+2*F2*sp.diff(F2,t)
T2 = sp.diff(F2,t,2)-2*sp.diff(F1,t,q)+3*sp.diff(F,q,2)+3*sp.diff(F,q)*F2+3*F*sp.diff(F2,q)-3*sp.diff(F,t)*F3-6*F*sp.diff(F3,t)+F1*sp.diff(F2,t)-2*F1*sp.diff(F1,q)
display(sp.Eq(T1,0),sp.Eq(T2,0))

# Store the auxiliary equations as derivative substitution rules.
aux = {sp.diff(w,t):r*w-F*F3-sp.diff(F1,q)/3+2*sp.diff(F2,t)/3,
       sp.diff(w,q):-w**2+F2*w+F3*r+sp.diff(F3,t)-F1*F3,
       sp.diff(r,t):r**2-F1*r-F*w+sp.diff(F,q)+F*F2,
       sp.diff(r,q):-r*w+F*F3-sp.diff(F2,t)/3+2*sp.diff(F1,q)/3}
for lhs,rhs in aux.items(): display(sp.Eq(lhs,rhs))
# Total derivative along solutions: v represents q-dot.
def Dt(expr):
    return sp.diff(expr,t)+v*sp.diff(expr,q)+f*sp.diff(expr,v)
# Verify the corrected canonical lambda formula using the determining equation.
lam = -F3*v**2-(F2-w)*v-r
residual = sp.simplify((Dt(lam)+lam**2-lam*sp.diff(f,v)-sp.diff(f,q)).subs(aux))
display(lam,residual)
assert residual == 0
# The earlier manuscript used the opposite sign of w; it is not generally valid.
old = -F3*v**2-(F2+w)*v-r
old_residual = sp.factor((Dt(old)+old**2-old*sp.diff(f,v)-sp.diff(f,q)).subs(aux))
display(old_residual)
assert old_residual != 0

# Verify the chain-rule identity underlying the transformation system.
pdes = {sp.diff(S,q,2):-(2*w-F2)*sp.diff(S,q)-F3*sp.diff(S,t),
        sp.diff(S,t,q):-w*sp.diff(S,t)+r*sp.diff(S,q),
        sp.diff(S,t,2):-(F1-2*r)*sp.diff(S,t)+F*sp.diff(S,q)}
for lhs,rhs in pdes.items(): display(sp.Eq(lhs,rhs))
# Both transformation functions obey the same scalar multiplier identity.
multiplier = -F1+2*r-2*w*v-F3*v**2
residual = sp.simplify((Dt(Dt(S))-multiplier*Dt(S)).subs(pdes))
display(residual)
assert residual == 0

# Check compatibility of mixed auxiliary derivatives: w_tq=w_qt, r_tq=r_qt.
# These differences recover the Lie–Tressé expressions up to factors.
wtq_wqt=sp.simplify((sp.diff(aux[sp.diff(w,t)],q)-sp.diff(aux[sp.diff(w,q)],t)).subs(aux))
rtq_rqt=sp.simplify((sp.diff(aux[sp.diff(r,t)],q)-sp.diff(aux[sp.diff(r,q)],t)).subs(aux))
assert sp.simplify(wtq_wqt+T1/3)==0
assert sp.simplify(rtq_rqt-T2/3)==0
display(sp.Eq(sp.Symbol('w_tq_minus_w_qt'),-T1/3),sp.Eq(sp.Symbol('r_tq_minus_r_qt'),T2/3))

# ## 4.1 Compatibility conditions
#
# For the cubic microbeam model, set the Lie–Tressé expressions to zero and solve for the quadratic and cubic restoring coefficients.

# Section 4.1 — Compatibility conditions

import sympy as sp
from IPython.display import display
sp.init_printing()
t, q, v = sp.symbols('t q v', real=True)

m=sp.symbols('m', positive=True)
ce,c1,A1,A2,A3,ys=sp.symbols('c_0e c_1 A_1 A_2 A_3 y_s', real=True)
F1=(ce+c1*q)/m
F=(A1*q+A2*q**2+A3*q**3)/m
# The general Lie–Tressé conditions simplify because F2=F3=0.
T1=sp.diff(F1,q,2)
T2=sp.expand(3*sp.diff(F,q,2)-2*sp.diff(F1,t,q)-2*F1*sp.diff(F1,q))
display(T1,sp.collect(T2,q))
# Poly extracts coefficients of each power of q; solve finds the restrictions.
conditions=sp.Poly(T2,q).all_coeffs()
compat=sp.solve(conditions,[A2,A3],dict=True)[0]
for lhs,rhs in compat.items(): display(sp.Eq(lhs,rhs))
assert T1==0 and sp.simplify(T2.subs(compat))==0

# For A3>0, solve for the two real branches of c1 and then c0e.
for branch in sp.solve(sp.Eq(A3,compat[A3]),c1): display(sp.Eq(c1,branch))
display(sp.Eq(ce,sp.solve(sp.Eq(A2,compat[A2]),ce)[0]))
c0=sp.symbols('c_0')
display(sp.Eq(c0,ce-c1*ys))
# Normalize the compatible equation using a=c0e/m and d=c1/(3m).
a,d,K=sp.symbols('a d K',real=True)
compatible=sp.expand((F1*v+F).subs(compat).subs({ce:m*a,c1:3*m*d,A1:m*K}))
display(compatible)
assert sp.simplify(compatible-((a+3*d*q)*v+K*q+a*d*q**2+d**2*q**3))==0

# ## 4.2 Auxiliary functions and canonical symmetry
#
# Choose the nonzero branch $w=1/q$, determine $r=dq$, and verify all four auxiliary equations and the symmetry determining equation.

# Section 4.2 — Auxiliary functions and canonical symmetry

import sympy as sp
from IPython.display import display
sp.init_printing()
t, q, v = sp.symbols('t q v', real=True)

a,d=sp.symbols('a d',real=True)
K=sp.Function('K')(t)
F1=a+3*d*q
F=K*q+a*d*q**2+d**2*q**3
# Integrate the separable equation w_q=-w^2 on its nonzero branch.
z=sp.symbols('z',nonzero=True)
display(sp.integrate(-1/z**2,z),sp.integrate(1,q))
h=sp.Function('h')(t)
w_general=1/(q+h)
assert sp.simplify(sp.diff(w_general,q)+w_general**2)==0
# Choose h(t)=0 and determine r from w_t=r*w-d.
w=1/q
r=sp.simplify((sp.diff(w,t)+d)/w)
display(w,r)
# Check all four auxiliary PDEs, not only the first two.
checks=[sp.diff(w,t)-r*w+d,sp.diff(w,q)+w**2,
        sp.diff(r,t)-(r**2-F1*r-F*w+sp.diff(F,q)),sp.diff(r,q)+r*w-2*d]
for check in checks:
    display(sp.simplify(check))
    assert sp.simplify(check)==0

# Verify the canonical symmetry on q != 0 for arbitrary K(t).
f=-F1*v-F
lam=w*v-r
Dt=lambda expr: sp.diff(expr,t)+v*sp.diff(expr,q)+f*sp.diff(expr,v)
residual=sp.simplify(Dt(lam)+lam**2-lam*sp.diff(f,v)-sp.diff(f,q))
display(lam,residual)
assert residual==0
# Show why the old sign in the earlier manuscript must be corrected.
old=-w*v-r
old_residual=sp.factor(Dt(old)+old**2-old*sp.diff(f,v)-sp.diff(f,q))
display(old_residual)
assert old_residual!=0

# ## 4.3 Point transformations and Abel’s identity
#
# Integrate the first transformation PDE, reduce the remaining equations to the companion equation, and compute the Jacobian.

# Section 4.3 — Transformation PDEs and Jacobian

import sympy as sp
from IPython.display import display
sp.init_printing()
t, q, v = sp.symbols('t q v', real=True)

a,d=sp.symbols('a d',real=True)
K=sp.Function('K')(t)
C,D=sp.Function('C')(t),sp.Function('D')(t)
# Integrate (q^2 S_q)_q=0 twice with respect to q.
Sq=C/q**2
S=sp.integrate(Sq,q)+D
display(S)
F=K*q+a*d*q**2+d**2*q**3
P1=sp.diff(S,q,2)+2*sp.diff(S,q)/q
P2=sp.diff(S,t,q)+sp.diff(S,t)/q-d*q*sp.diff(S,q)
P3=sp.diff(S,t,2)+(a+d*q)*sp.diff(S,t)-F*sp.diff(S,q)
# Replace D' and D'' using the second PDE.
P3=sp.simplify(P3.subs({sp.diff(D,t):d*C,sp.diff(D,t,2):d*sp.diff(C,t)}))
display(sp.simplify(P1),sp.simplify(P2),P3)
assert sp.simplify(P1)==0
assert sp.simplify(P2-(sp.diff(D,t)-d*C)/q)==0
assert sp.simplify(P3+(sp.diff(C,t,2)+a*sp.diff(C,t)+K*C)/q)==0

# Construct the two transformations using fundamental solutions C1,C2.
C1,C2,I1,I2=[sp.Function(name)(t) for name in ('C_1','C_2','I_1','I_2')]
phi=d*I1-C1/q
psi=d*I2-C2/q
# Matrix.det() computes the determinant of the Jacobian matrix.
J=sp.Matrix([[sp.diff(phi,t),sp.diff(phi,q)],[sp.diff(psi,t),sp.diff(psi,q)]]).det()
J=sp.simplify(J.subs({sp.diff(I1,t):C1,sp.diff(I2,t):C2}))
W=C1*sp.diff(C2,t)-sp.diff(C1,t)*C2
display(J)
assert sp.simplify(J-W/q**3)==0
# Abel's identity follows by differentiating the Wronskian and using the ODE.
rule={sp.diff(Ci,t,2):-a*sp.diff(Ci,t)-K*Ci for Ci in (C1,C2)}
assert sp.simplify(sp.diff(W,t).subs(rule)+a*W)==0
# W(0)=1 for the normalized fundamental pair.
display(sp.exp(-a*t)/q**3)

# ## 4.4 General analytical solution
#
# Use the already established free-particle theorem directly: substitute the transformations into the straight-line solution and solve for displacement. The exchanged chart is also verified.

# Section 4.4 — General analytical solution
import sympy as sp
from IPython.display import display
sp.init_printing()
t,q,d,alpha,beta=sp.symbols('t q d alpha beta',real=True)
C1,C2,I1,I2=[sp.Function(name)(t) for name in ('C_1','C_2','I_1','I_2')]
phi=d*I1-C1/q
psi=d*I2-C2/q
# The established linearization theorem gives u=alpha*tau+beta.
# Substitute the two point transformations and solve directly for q.
relation=sp.Eq(psi,alpha*phi+beta)
display(relation)
q_solution=sp.solve(relation,q)[0]
expected=(C2-alpha*C1)/(d*(I2-alpha*I1)-beta)
assert sp.simplify(q_solution-expected)==0
display(sp.Eq(q,expected))
# Z=C2-alpha*C1 is a solution of the same linear companion equation.
a=sp.symbols('a',real=True); K=sp.Function('K')(t)
Z=C2-alpha*C1
rule={sp.diff(Ci,t,2):-a*sp.diff(Ci,t)-K*Ci for Ci in (C1,C2)}
assert sp.simplify((sp.diff(Z,t,2)+a*sp.diff(Z,t)+K*Z).subs(rule))==0
# The exchanged chart (phi=alpha*psi+beta) gives the same quotient form.
other=(C1-alpha*C2)/(d*(I1-alpha*I2)-beta)
assert sp.simplify(sp.solve(sp.Eq(phi,alpha*psi+beta),q)[0]-other)==0
display(sp.Eq(q,other))

# ## 4.5 Arbitrary initial conditions
#
# Verify the quotient representation and its initial conditions by direct substitution. The solution is valid on the connected interval containing the initial time where the denominator is nonzero.

# Section 4.5 — Exact quotient solution and initial data

import sympy as sp
from IPython.display import display
sp.init_printing()
t, q, v = sp.symbols('t q v', real=True)

a,d=sp.symbols('a d',real=True)
K=sp.Function('K')(t)
Q,H=sp.Function('q')(t),sp.Function('H')(t)
Z=Q*H
# H'=d*q*H. Differentiate this rule to obtain H''.
H1=d*Q*H
H2=sp.diff(H1,t).subs(sp.diff(H,t),H1)
rule={sp.diff(H,t,2):H2,sp.diff(H,t):H1}
Z1=sp.expand(sp.diff(Z,t).subs(rule))
Z2=sp.expand(sp.diff(Z,t,2).subs(rule))
display(sp.factor(Z1),sp.factor(Z2))
# The linear companion equation is exactly H times the nonlinear equation.
nonlinear=sp.diff(Q,t,2)+(a+3*d*Q)*sp.diff(Q,t)+K*Q+a*d*Q**2+d**2*Q**3
assert sp.simplify(Z2+a*Z1+K*Z-H*nonlinear)==0
q0,v0=sp.symbols('q_0 v_0')
# Substitute initial data H(0)=1, q(0)=q0 and q'(0)=v0.
initial={Q:q0,H:1,sp.diff(Q,t):v0}
display(Z.subs(initial,simultaneous=True),Z1.subs(initial,simultaneous=True))
assert Z1.subs(initial,simultaneous=True)==v0+d*q0**2

# Return from the shifted coordinate q to the physical displacement y.
ys=sp.symbols('y_s',real=True)
Zfun=sp.Function('Z')(t)
Hfun=1+d*sp.Integral(sp.Function('Z')(sp.Symbol('s')),(sp.Symbol('s'),0,t))
display(sp.Eq(Q,Zfun/Hfun),sp.Eq(sp.Function('y')(t),ys+Zfun/Hfun))

# ## 4.6 Closed-form solution under DC actuation
#
# Verify underdamped, critical and overdamped formulas for the companion solution and explicit denominator when constant stiffness is positive.

# Section 4.6 — Closed-form solution under DC actuation
import sympy as sp
from IPython.display import display
sp.init_printing()
t=sp.symbols('t',real=True)
a,d,q0,v0,ys=sp.symbols('a d q_0 v_0 y_s',real=True)
beta=sp.symbols('beta',positive=True)
p0=v0+d*q0**2
# beta=sqrt(abs(Delta)); choose the appropriate stiffness for each regime.
cases={
 'Underdamped':(a**2/4+beta**2,sp.cos(beta*t),sp.sin(beta*t)/beta),
 'Critical':(a**2/4,sp.Integer(1),t),
 'Overdamped':(a**2/4-beta**2,sp.cosh(beta*t),sp.sinh(beta*t)/beta)}
for name,(K,f,g) in cases.items():
    print(name)
    Z=sp.exp(-a*t/2)*(q0*f+(p0+a*q0/2)*g)
    # Verify the companion ODE and its initial data.
    assert sp.simplify(sp.diff(Z,t,2)+a*sp.diff(Z,t)+K*Z)==0
    assert sp.simplify(Z.subs(t,0)-q0)==0
    assert sp.simplify(sp.diff(Z,t).subs(t,0)-p0)==0
    I=(p0+a*q0-sp.diff(Z,t)-a*Z)/K
    # This explicit denominator contains no integrals or derivatives.
    H=1+d/K*(p0+a*q0-sp.exp(-a*t/2)*((p0+a*q0)*f+(a*p0/2+(a*a/2-K)*q0)*g))
    assert sp.simplify(H-(1+d*I))==0
    assert sp.simplify(H.subs(t,0)-1)==0
    assert sp.simplify(sp.diff(I,t)-Z)==0
    assert sp.simplify(I.subs(t,0))==0
    # Verify q'(0) without expanding a large rational expression.
    assert sp.simplify((sp.diff(Z,t)-Z*d*Z).subs(t,0)-v0)==0
    display(sp.Eq(sp.Symbol('Z'),Z),sp.Eq(sp.Symbol('H'),H))
    # Display the explicit q and y using the separate expressions for Z and H.
    display(sp.Eq(sp.Symbol('q'),sp.Symbol('Z')/sp.Symbol('H')),
            sp.Eq(sp.Symbol('y'),ys+sp.Symbol('Z')/sp.Symbol('H')))

# ## 5. Designed damping and variable stiffness
#
# Verify both ideal feedback forces, the arbitrary time-dependent stiffness compatibility test, and the nondimensional damped Mathieu equation.

# Section 5 — Feedback and time-dependent stiffness

import sympy as sp
from IPython.display import display
sp.init_printing()
t, q, v = sp.symbols('t q v', real=True)

m=sp.symbols('m',positive=True)
c0,c1,a,d,K0=sp.symbols('c_0 c_1 a d K_0',real=True)
y=sp.symbols('y',real=True)
cp=sp.Function('c_p')(y)
K=sp.Function('K')(t)
# Moving the signed feedback force to the left changes effective damping.
Ffb=(cp-c0-c1*y)*v
assert sp.simplify(cp*v-Ffb-(c0+c1*y)*v)==0
# A separate stiffness feedback changes only the linear restoring term.
Fs=-m*(K-K0)*q
assert sp.simplify(m*K0*q-Fs-m*K*q)==0
display(Ffb,Fs)
# Lie–Tressé conditions for arbitrary smooth K(t) and constant a,d.
F1=a+3*d*q
F=K*q+a*d*q**2+d**2*q**3
assert sp.diff(F1,q,2)==0
assert sp.simplify(3*sp.diff(F,q,2)-2*sp.diff(F1,t,q)-2*F1*sp.diff(F1,q))==0

# Change time from t to s=omega0*t in the companion equation.
s=sp.symbols('s',real=True)
omega0=sp.symbols('omega_0',positive=True)
eta,nu,gamma=sp.symbols('eta nu gamma',real=True)
Z=sp.Function('Z')
expr=sp.diff(Z(omega0*t),t,2)+a*sp.diff(Z(omega0*t),t)+omega0**2*(1+eta*sp.cos(nu*omega0*t))*Z(omega0*t)
# subs replaces the time scale and damping coefficient; doit evaluates derivatives.
expr=sp.simplify(expr.subs({a:gamma*omega0,t:s/omega0})/omega0**2)
expected=sp.diff(Z(s),s,2)+gamma*sp.diff(Z(s),s)+(1+eta*sp.cos(nu*s))*Z(s)
display(expr)
assert sp.simplify(expr.doit()-expected)==0

# Feedback power can have either sign; the total effective damping is c0+c1*y.
display(sp.Eq(sp.Symbol('P_fb'),sp.expand(Ffb*v)))
# The quotient proof holds for arbitrary K(t), not only for sinusoidal K(t).
Q,H=sp.Function('q')(t),sp.Function('H')(t)
H1=d*Q*H
H2=sp.diff(H1,t).subs(sp.diff(H,t),H1)
companion=sp.diff(Q*H,t,2)+a*sp.diff(Q*H,t)+K*Q*H
nonlinear=sp.diff(Q,t,2)+(a+3*d*Q)*sp.diff(Q,t)+K*Q+a*d*Q**2+d**2*Q**3
assert sp.simplify(companion.subs({sp.diff(H,t,2):H2,sp.diff(H,t):H1})-H*nonlinear)==0

# ## 6. Nondimensionalization, force error and perturbation expansion
#
# Derive the dimensionless equation and force truncation error. The manuscript uses the direct quotient expansion; the conventional perturbation equations are also checked here for reproducibility.

# Section 6 — Dimensionless equation, force error and perturbation derivatives

import sympy as sp
from IPython.display import display
sp.init_printing()
t, q, v = sp.symbols('t q v', real=True)

s=sp.symbols('s',real=True)
g,omega,m=sp.symbols('g_s omega_0 m',positive=True)
a,d,gamma,delta=sp.symbols('a d gamma delta',real=True)
x=sp.Function('x')(s)
# Use q=g_s*x, q_dot=g_s*omega*x_s, q_ddot=g_s*omega^2*x_ss.
Q=g*x; Q1=g*omega*sp.diff(x,s); Q2=g*omega**2*sp.diff(x,s,2)
scaled=sp.simplify((Q2+(a+3*d*Q)*Q1+omega**2*Q+a*d*Q**2+d**2*Q**3)/(g*omega**2))
scaled=sp.expand(scaled.subs({a:gamma*omega,d:delta*omega/g}))
display(scaled)
assert sp.simplify(scaled-(sp.diff(x,s,2)+(gamma+3*delta*x)*sp.diff(x,s)+x+gamma*delta*x**2+delta**2*x**3))==0
# Relative force error: absolute value may be removed for |x|<1.
z=sp.symbols('x',real=True)
error=sp.expand(1-(1-z)**2*(1+2*z+3*z**2+4*z**3))
display(sp.factor(error))
assert error==5*z**4-4*z**5

# Introduce a small initial amplitude e and expand the nonlinear equation.
e=sp.symbols('e')
u1,u2,u3=[sp.Function(name)(s) for name in ('u_1','u_2','u_3')]
X=e*u1+e**2*u2+e**3*u3
L=lambda u: sp.diff(u,s,2)+gamma*sp.diff(u,s)+u
res=sp.expand(L(X)+3*delta*X*sp.diff(X,s)+gamma*delta*X**2+delta**2*X**3)
# Extract each power of e using coeff.
expected=[L(u1),L(u2)+3*delta*u1*sp.diff(u1,s)+gamma*delta*u1**2,L(u3)+3*delta*(u1*sp.diff(u2,s)+u2*sp.diff(u1,s))+2*gamma*delta*u1*u2+delta**2*u1**3]
for j,eq in enumerate(expected,1):
    coefficient=res.coeff(e,j)
    display(sp.Eq(coefficient,0))
    assert sp.simplify(coefficient-eq)==0
# Expand the exact quotient and recover the explicit perturbation coefficients.
U,V,P,R=sp.symbols('U V P R')
series=sp.series((e*U+e**2*V)/(1+e*P+e**2*R),e,0,4).removeO().expand()
for j in range(1,4): display(series.coeff(e,j))
assert sp.simplify(series.coeff(e,3)-(U*(P**2-R)-V*P))==0

# ## Appendix A. First clamped–clamped mode
#
# For the dimensionless coordinate $\xi\in[0,1]$, the Euler–Bernoulli mode solves the clamped boundary conditions. The characteristic root obeys $\cosh\beta_1\cos\beta_1=1$. We independently recompute the normalized mode and the two modal integrals; the numerical benchmark uses the rounded values in the manuscript to reproduce its tables.

# Verify the clamped–clamped eigenvalue and modal integrals independently.
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

beta_mode = brentq(lambda b: np.cosh(b)*np.cos(b)-1, 4.5, 5.0)
sigma_mode = (np.cosh(beta_mode)-np.cos(beta_mode))/(np.sinh(beta_mode)-np.sin(beta_mode))

# Unnormalized first mode and its derivative with respect to xi=z/L.
def mode_raw(xi):
    z = beta_mode*xi
    return np.cosh(z)-np.cos(z)-sigma_mode*(np.sinh(z)-np.sin(z))

def mode_raw_prime(xi):
    z = beta_mode*xi
    return beta_mode*(np.sinh(z)+np.sin(z)-sigma_mode*(np.cosh(z)-np.cos(z)))

# Normalize at midspan so that the generalized displacement is the midspan displacement.
midspan = mode_raw(0.5)
Phi = lambda xi: mode_raw(xi)/midspan
Phi_prime = lambda xi: mode_raw_prime(xi)/midspan
J1_verified = quad(lambda xi: Phi_prime(xi)**2, 0, 1, epsabs=1e-12)[0]
J2_verified = quad(lambda xi: Phi(xi)**2, 0, 1, epsabs=1e-12)[0]
np.testing.assert_allclose([Phi(0), Phi(1), Phi_prime(0), Phi_prime(1)], 0, atol=1e-10)
np.testing.assert_allclose([beta_mode,J1_verified,J2_verified], [4.730041,4.877717,0.396478], atol=5e-7,rtol=0)
print(f'beta_1 = {beta_mode:.12f}; J_1 = {J1_verified:.12f}; J_2 = {J2_verified:.12f}')

# ## Appendices A–B. Modal coefficients and mechanical energy
#
# Compute the benchmark coefficients with the manuscript’s rounded modal constants. Differentiate the energy of the autonomous cubic model to verify the damping power identity.

# Appendices A and B — Modal coefficients and energy identity

import sympy as sp
from IPython.display import display
sp.init_printing()
t, q, v = sp.symbols('t q v', real=True)

# Appendix A: evaluate the supplied modal constants and geometry.
import math
L,bw,h,E,rho=210e-6,100e-6,1.5e-6,169e9,2330
beta,J2,J1=4.730041,0.396478,4.877717
Acs=bw*h
I=bw*h**3/12
omega1=beta**2*math.sqrt(E*I/(rho*Acs*L**4))
mass=rho*Acs*L*J2
k1=mass*omega1**2
k3=E*Acs*J1**2/(2*L**3)
for name,value in [('Acs',Acs),('I',I),('m',mass),('k1',k1),('k3',k3),('f1 (Hz)',omega1/(2*math.pi))]: print(name,value)

# Appendix B: differentiate the energy and substitute the cubic ODE.
m=sp.symbols('m',positive=True)
ce,c1,A1,A2,A3=sp.symbols('c_0e c_1 A_1 A_2 A_3',real=True)
energy=m*v**2/2+A1*q**2/2+A2*q**3/3+A3*q**4/4
f=(-(ce+c1*q)*v-A1*q-A2*q**2-A3*q**3)/m
energy_dot=sp.factor(sp.diff(energy,q)*v+sp.diff(energy,v)*f)
display(energy_dot)
assert sp.simplify(energy_dot+(ce+c1*q)*v**2)==0

# ## Verification summary

# Reaching this cell without an AssertionError means every preceding test passed.
print('All symbolic identities and modal-integral checks passed.')
