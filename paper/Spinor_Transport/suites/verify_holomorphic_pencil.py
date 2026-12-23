"""
Verification suite, Part 5: the complexified pencil and the holomorphic
angle law.  Companion to verify_spinor_transport.py (Parts 0-4).

Algebraic claims under test (derived on paper 2026-07-10):

 T-A (ray-pair reduction / C* pencil):
   The SL(2,C) stabilizer of an ordered pair of DISTINCT celestial
   points [o],[i] is {D_w} ~ C*, where in the normalized frame (o,i):
       K   := -o<i,.> - i<o,.>     (K o = o, K i = -i, K^2 = 1, tr K = 0)
       D_w := cosh(w/2) 1 + sinh(w/2) K ,   w in C  (mod 4 pi i).
   Transporters matching ray pairs at two ends: g_w = g0 D_w with g0
   the dyad transporter.  Any h in SL(2,C) with h[o]=[o'], h[i]=[i']
   equals g0 D_w for some w.

 T-B (holomorphic angle law):
   (1/2) tr g_w = A cosh(w/2) + B sinh(w/2),
   A =  ( <o,i'> - <i,o'> )/2 ,   B = -( <o,i'> + <i,o'> )/2 .

 T-C (Euclidean reduction):
   For SU(2) data with frames (phi, -phi^c), (psi, -psi^c):
   K = a.sigma,  D_{2 i beta} = e^{i beta a.sigma},  A = Re s,
   B = i Im s, and (1/2) tr g_{2 i beta} = Re( e^{i beta} s ):
   the verified SU(2) angle law is the elliptic slice.

 T-D (bracket-flagpole relation):  l.n = 2 |<o,i>|^2 , SL(2,C)-invariant.

 T-E (parabolic degeneration): merging the two sky-points kills the
   C* pencil: <o,i> -> 0, normalized K diverges; the stabilizer of a
   single point contains the unipotent N_b, whose Mobius map has a
   DOUBLE fixed point (the merged pair).
"""

import numpy as np

rng = np.random.default_rng(20260710)
TOL = 1e-10
sig = [np.array([[0,1],[1,0]],dtype=complex),
       np.array([[0,-1j],[1j,0]],dtype=complex),
       np.array([[1,0],[0,-1]],dtype=complex)]
I2 = np.eye(2,dtype=complex)
eps = np.array([[0,1],[-1,0]],dtype=complex)
def brk(x,y): return x@eps@y

results=[]
def check(name, ok, detail=""):
    results.append((name,ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}"+(f"  ({detail})" if detail else ""))

def rand_frame():
    o = rng.standard_normal(2)+1j*rng.standard_normal(2)
    i = rng.standard_normal(2)+1j*rng.standard_normal(2)
    return o, i/brk(o,i)
def dyad_transporter(o,i,op,ip_):
    e0,e1 = np.array([1,0]), np.array([0,1])
    return np.column_stack([-op*brk(i,e0)+ip_*brk(o,e0),
                            -op*brk(i,e1)+ip_*brk(o,e1)])
def Kmat(o,i):
    e0,e1 = np.array([1,0]), np.array([0,1])
    return np.column_stack([-o*brk(i,e0)-i*brk(o,e0),
                            -o*brk(i,e1)-i*brk(o,e1)])
def Dw(w,o,i):
    return np.cosh(w/2)*I2 + np.sinh(w/2)*Kmat(o,i)
def same_ray(x,y):
    return np.linalg.norm(np.outer(x,y)-np.outer(y,x)) < 1e-8*max(1,np.linalg.norm(x)*np.linalg.norm(y))

# ---------------------------------------------------------------
print("="*70); print("T-A: C* pencil"); print("="*70)
ok_K, ok_stab, ok_family, ok_complete = True, True, True, True
for _ in range(300):
    o,i = rand_frame(); op,ip_ = rand_frame()
    K = Kmat(o,i)
    ok_K &= (np.allclose(K@o,o,atol=1e-8) and np.allclose(K@i,-i,atol=1e-8)
             and np.allclose(K@K,I2,atol=1e-8) and abs(np.trace(K))<1e-9
             and abs(np.linalg.det(K)+1)<1e-9)
    w = rng.standard_normal()+1j*rng.standard_normal()
    D = Dw(w,o,i)
    ok_stab &= (abs(np.linalg.det(D)-1)<1e-8 and same_ray(D@o,o) and same_ray(D@i,i))
    g0 = dyad_transporter(o,i,op,ip_)
    gw = g0@D
    ok_family &= same_ray(gw@o,op) and same_ray(gw@i,ip_) and abs(np.linalg.det(gw)-1)<1e-8
    # completeness: general ray-pair-matching h with det 1 is g0 D_w
    alpha = np.exp(rng.standard_normal()+1j*rng.uniform(0,2*np.pi))
    e0,e1 = np.array([1,0]), np.array([0,1])
    h = np.column_stack([-alpha*op*brk(i,e0)+(1/alpha)*ip_*brk(o,e0),
                         -alpha*op*brk(i,e1)+(1/alpha)*ip_*brk(o,e1)])
    ok_complete &= (abs(np.linalg.det(h)-1)<1e-8
                    and np.allclose(h, g0@Dw(2*np.log(alpha),o,i), atol=1e-7))
check("T-A K: Ko=o, Ki=-i, K^2=1, trK=0, detK=-1 (300 frames)", ok_K)
check("T-A D_w fixes both rays, det=1, for random complex w", ok_stab)
check("T-A g_w = g0 D_w matches ray pairs at both ends", ok_family)
check("T-A completeness: every det-1 ray-pair matcher is g0 D_w", ok_complete)

# counting: dim of stabilizer is 2 (real): D_w depends on w in C, and
# D_w = D_{w'} iff w = w' mod 4 pi i  -- spot check
o,i = rand_frame()
check("T-A periodicity D_{w+4 pi i} = D_w, D_{w+2 pi i} = -D_w",
      np.allclose(Dw(0.3+4j*np.pi,o,i), Dw(0.3,o,i), atol=1e-8) and
      np.allclose(Dw(0.3+2j*np.pi,o,i), -Dw(0.3,o,i), atol=1e-8))

# ---------------------------------------------------------------
print("="*70); print("T-B: holomorphic angle law"); print("="*70)
max_err=0
for _ in range(500):
    o,i = rand_frame(); op,ip_ = rand_frame()
    g0 = dyad_transporter(o,i,op,ip_)
    A = 0.5*(brk(o,ip_) - brk(i,op))
    B = -0.5*(brk(o,ip_) + brk(i,op))
    w = 2*(rng.standard_normal()+1j*rng.standard_normal())
    lhs = 0.5*np.trace(g0@Dw(w,o,i))
    rhs = A*np.cosh(w/2) + B*np.sinh(w/2)
    max_err = max(max_err, abs(lhs-rhs))
check("T-B (1/2)tr g_w = A cosh(w/2) + B sinh(w/2), bracket A,B (500 sweeps)",
      max_err<1e-8, f"max err={max_err:.2e}")
# sanity: at w=0, A = (1/2) tr g0
o,i = rand_frame(); op,ip_ = rand_frame()
check("T-B A = (1/2)tr g0 at w=0",
      abs(0.5*(brk(o,ip_)-brk(i,op)) - 0.5*np.trace(dyad_transporter(o,i,op,ip_)))<1e-9)

# ---------------------------------------------------------------
print("="*70); print("T-C: Euclidean (elliptic) reduction"); print("="*70)
def spinor(t,p,g): return np.exp(1j*g)*np.array([np.exp(-1j*p/2)*np.cos(t/2),
                                                 np.exp( 1j*p/2)*np.sin(t/2)])
def rand_spinor(): return spinor(rng.uniform(0,np.pi),rng.uniform(0,2*np.pi),rng.uniform(0,2*np.pi))
def conj_spinor(x): return 1j*sig[1]@x.conj()
def su2_transporter(ph,ps):
    return np.outer(ps,ph.conj())+np.outer(conj_spinor(ps),conj_spinor(ph).conj())

okC = True; max_slice_err = 0
for _ in range(300):
    ph, ps = rand_spinor(), rand_spinor()
    s = ph.conj()@ps
    a = np.real(np.array([ph.conj()@(m@ph) for m in sig]))
    o,i   = ph, -conj_spinor(ph)          # <phi,-phi^c> = +1
    op,ip_= ps, -conj_spinor(ps)
    okC &= abs(brk(o,i)-1)<1e-10 and abs(brk(op,ip_)-1)<1e-10
    # K = a.sigma
    asig = sum(a[k]*sig[k] for k in range(3))
    okC &= np.allclose(Kmat(o,i), asig, atol=1e-9)
    # dyad transporter = Theorem-1 transporter
    g0 = dyad_transporter(o,i,op,ip_)
    okC &= np.allclose(g0, su2_transporter(ph,ps), atol=1e-9)
    # A = Re s, B = i Im s
    A = 0.5*(brk(o,ip_)-brk(i,op)); B = -0.5*(brk(o,ip_)+brk(i,op))
    okC &= abs(A-np.real(s))<1e-9 and abs(B-1j*np.imag(s))<1e-9
    # elliptic slice: D_{2 i beta} = e^{i beta a.sigma}; angle law
    beta = rng.uniform(0,2*np.pi)
    expb = np.cos(beta)*I2+1j*np.sin(beta)*asig
    okC &= np.allclose(Dw(2j*beta,o,i), expb, atol=1e-9)
    max_slice_err = max(max_slice_err,
        abs(0.5*np.trace(g0@Dw(2j*beta,o,i)) - np.real(np.exp(1j*beta)*s)))
check("T-C frames (phi,-phi^c): K=a.sigma; dyad g0 = Theorem-1 g; "
      "A=Re s, B=i Im s; D_{2ib}=e^{ib a.sigma}", okC)
check("T-C elliptic slice angle law (1/2)tr g_w = Re(e^{ib} s)",
      max_slice_err<1e-9, f"max err={max_slice_err:.2e}")
# Pancharatnam sub-slice = the P2-verified law cos(Th/2)cos(beta)
ph = rand_spinor(); ps = rand_spinor()
ps = ps*np.exp(-1j*np.angle(ph.conj()@ps)); s = np.real(ph.conj()@ps)
o,i = ph,-conj_spinor(ph); op,ip_ = ps,-conj_spinor(ps)
g0 = dyad_transporter(o,i,op,ip_); ok=True
for beta in np.linspace(0,2*np.pi,37):
    ok &= abs(0.5*np.real(np.trace(g0@Dw(2j*beta,o,i))) - s*np.cos(beta))<1e-9
check("T-C Pancharatnam sub-slice reproduces verified P2 angle law", ok)

# ---------------------------------------------------------------
print("="*70); print("T-D: bracket-flagpole relation"); print("="*70)
sigbar=[I2]+sig; eta=np.diag([1.,-1,-1,-1])
def flag(x): return np.real(np.array([x.conj()@(m@x) for m in sigbar]))
okD=True
for _ in range(300):
    o = rng.standard_normal(2)+1j*rng.standard_normal(2)
    i = rng.standard_normal(2)+1j*rng.standard_normal(2)
    l,n = flag(o), flag(i)
    okD &= abs(l@eta@n - 2*abs(brk(o,i))**2) < 1e-8*max(1,abs(l@eta@n))
    m = rng.standard_normal((2,2))+1j*rng.standard_normal((2,2))
    g = m/np.sqrt(np.linalg.det(m))
    okD &= abs(brk(g@o,g@i)-brk(o,i))<1e-8
    okD &= abs(flag(g@o)@eta@flag(g@i) - l@eta@n) < 1e-7*max(1,abs(l@eta@n))
check("T-D l.n = 2|<o,i>|^2, bracket and product SL(2,C)-invariant", okD)

# ---------------------------------------------------------------
print("="*70); print("T-E: parabolic degeneration"); print("="*70)
o = np.array([1.0,0.0],dtype=complex)
print("   ||K|| as second point i -> o (merged sky-points):")
okE=True; prev=0
for epsl in [1e-1,1e-2,1e-3,1e-4]:
    x = np.array([0,1],dtype=complex)
    i_raw = o + epsl*x
    i = i_raw/brk(o,i_raw)
    Kn = np.linalg.norm(Kmat(o,i))
    print(f"     eps={epsl:.0e}   ||K|| = {Kn:.3e}   eps*||K|| = {epsl*Kn:.4f}")
    okE &= Kn > prev; prev = Kn
check("T-E normalized K diverges as points merge (pencil dies)", okE)
b = 0.6-0.2j
Nb = np.array([[1,b],[0,1]],dtype=complex)
# Mobius fixed points of Nb: z' = z + b on the chart with [o] at infinity;
# in homogeneous solve: Nb (z,1)^T ~ (z,1)^T -> z+b = z : none finite; the
# double fixed point is [o]=(1,0).  Verify: eigenvectors of Nb.
vals, vecs = np.linalg.eig(Nb)
rays = [vecs[:,k]/np.linalg.norm(vecs[:,k]) for k in range(2)]
check("T-E N_b has a DOUBLE fixed point at [o] (eigenvalues 1,1; single ray)",
      np.allclose(vals,[1,1]) and same_ray(rays[0],o) and same_ray(rays[1],o))

print("="*70)
fails=[n for n,ok in results if not ok]
print(f"SUMMARY: {len(results)-len(fails)}/{len(results)} PASS"+
      (f"  FAILURES: {fails}" if fails else "  -- all green"))
import sys; sys.exit(1 if fails else 0)
