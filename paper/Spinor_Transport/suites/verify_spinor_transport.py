"""
Numerical verification suite for 'Spinors as endpoint data for
transport', draft v1.  Run in Blue's absence; to be reviewed by Blue.

Protocol: unit tests on known cases FIRST (fail -> stop trusting
everything downstream), then randomized sweeps, then rival-law
discrimination tests.

Conventions under test:
  g = c0*I + i c.sigma ;  oriented rotation axis n_hat(g) = -c/|c| ;
  adjoint action  v.sigma -> g v.sigma g^dagger  (right-handed about n_hat).
  Symplectic bracket <a,b> = a^0 b^1 - a^1 b^0   (eps_01 = +1).
"""

import numpy as np

rng = np.random.default_rng(20260709)
TOL = 1e-12
sig = [np.array([[0,1],[1,0]],dtype=complex),
       np.array([[0,-1j],[1j,0]],dtype=complex),
       np.array([[1,0],[0,-1]],dtype=complex)]
I2 = np.eye(2,dtype=complex)

results = []
def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

# ---------- basic constructions ----------
def spinor(theta, phi, gamma):
    return np.exp(1j*gamma)*np.array([np.exp(-1j*phi/2)*np.cos(theta/2),
                                      np.exp( 1j*phi/2)*np.sin(theta/2)])
def rand_spinor():
    return spinor(rng.uniform(0,np.pi), rng.uniform(0,2*np.pi), rng.uniform(0,2*np.pi))
def bloch(x):
    return np.real(np.array([x.conj()@(s@x) for s in sig]))
def conj_spinor(x):                       # x^c = i sigma_2 conj(x)
    return 1j*sig[1]@x.conj()
def transporter(ph, ps):                  # Theorem 1, first form
    return np.outer(ps, ph.conj()) + np.outer(conj_spinor(ps), conj_spinor(ph).conj())
def bilinears(ph, ps):                    # s, V
    return ph.conj()@ps, np.array([ph.conj()@(s@ps) for s in sig])
def c0_c(g):                              # g = c0 I + i c.sigma
    c0 = np.real(np.trace(g))/2
    c  = np.array([np.trace(g@s)/(2j) for s in sig])
    assert np.max(np.abs(np.imag(c))) < 1e-10
    return c0, np.real(c)
def su2_exp(beta, n):                     # e^{i beta n.sigma}
    ns = n[0]*sig[0]+n[1]*sig[1]+n[2]*sig[2]
    return np.cos(beta)*I2 + 1j*np.sin(beta)*ns
def rotation_of(g):                       # SO(3) matrix of adjoint action
    R = np.zeros((3,3))
    for j in range(3):
        M = g@sig[j]@g.conj().T
        for i in range(3):
            R[i,j] = np.real(np.trace(M@sig[i]))/2
    return R

# =====================================================================
print("="*70); print("PART 0: mandatory unit tests on known cases"); print("="*70)

# U0.1 identity transport
ph = rand_spinor(); g = transporter(ph, ph)
check("U0.1 identity transport g(phi,phi)=I", np.allclose(g, I2, atol=TOL))

# U0.2 the x->y worked example from the hinge-converse session
ph = np.array([1,1])/np.sqrt(2)
ps = np.exp(-1j*np.pi/4)*np.array([1,1j])/np.sqrt(2)
s, V = bilinears(ph, ps)
g = transporter(ph, ps); c0, c = c0_c(g)
ok = (abs(s - np.sqrt(2)/2) < TOL and np.allclose(np.imag(V), [0,0,-np.sqrt(2)/2], atol=TOL))
check("U0.2 worked example: s=sqrt2/2, ImV=-(sqrt2/2)e_z", ok)
R = rotation_of(g)
check("U0.2 rotation maps x->y about +z (axis = -c_hat)",
      np.allclose(R@[1,0,0], [0,1,0], atol=1e-10) and c[2] < 0)

# U0.3 Theorem-1 bilinear form of g
gs = np.real(s)*I2 + 1j*(np.imag(V)[0]*sig[0]+np.imag(V)[1]*sig[1]+np.imag(V)[2]*sig[2])
check("U0.3 g = Re(s) I + i ImV.sigma", np.allclose(g, gs, atol=TOL))

# U0.4 psi = -phi gives g = -I (4pi seed)
ph = rand_spinor(); g = transporter(ph, -ph)
check("U0.4 antipodal decorated pair -> g = -I", np.allclose(g, -I2, atol=TOL))

# =====================================================================
print("="*70); print("PART 1: Theorem 1, master identities, pencil (random sweep)"); print("="*70)
N = 2000
errs = {k:0.0 for k in ["unit","map","det","bilin","m1","m2","m3","m4","pencil"]}
for _ in range(N):
    ph, ps = rand_spinor(), rand_spinor()
    a, b = bloch(ph), bloch(ps)
    s, V = bilinears(ph, ps)
    g = transporter(ph, ps)
    errs["unit"]  = max(errs["unit"],  np.max(np.abs(g@g.conj().T - I2)))
    errs["map"]   = max(errs["map"],   np.max(np.abs(g@ph - ps)))
    errs["det"]   = max(errs["det"],   abs(np.linalg.det(g)-1))
    gs = np.real(s)*I2 + 1j*sum(np.imag(V)[k]*sig[k] for k in range(3))
    errs["bilin"] = max(errs["bilin"], np.max(np.abs(g-gs)))
    Rr, Ii = np.real(V), np.imag(V)
    errs["m1"] = max(errs["m1"], np.max(np.abs(np.real(np.conj(s)*V) - (a+b)/2)))
    errs["m2"] = max(errs["m2"], np.max(np.abs(2*np.cross(Rr,Ii) - (b-a))))
    errs["m3"] = max(errs["m3"], abs(V@V - s**2))
    errs["m4"] = max(errs["m4"], abs(abs(s)**2 + np.linalg.norm(V)**2 - 2))
    errs["pencil"] = max(errs["pencil"], abs(Ii@(a-b)))
for k,v in errs.items():
    check(f"P1 {k} (max err over {N} random pairs)", v < 1e-10, f"max={v:.2e}")

# ---- P0b: the dihedral representation as DEFINED in Sec. II.B ----
okd=True
for _ in range(300):
    th=rng.uniform(0.05,np.pi-0.05); ph=rng.uniform(0,2*np.pi); ga=rng.uniform(0,2*np.pi)
    n=np.array([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]); z=np.array([0,0,1.])
    Np=(z+n)/np.linalg.norm(z+n); Nm=(z-n)/np.linalg.norm(z-n)
    tp=np.arccos(np.clip(Np@z,-1,1)); tm=np.arccos(np.clip(Nm@z,-1,1))
    okd &= abs(tp-th/2)<1e-10 and abs(tm-(np.pi/2-th/2))<1e-10        # bisector tilts
    okd &= abs(np.cos(tp)-np.cos(th/2))<1e-10                          # apparent radii
    okd &= abs(np.cos(tm)-np.sin(th/2))<1e-10
    xi=np.exp(1j*ga)*np.array([np.exp(-1j*ph/2)*np.cos(th/2),np.exp(1j*ph/2)*np.sin(th/2)])
    m1,m2=np.angle(xi[0]),np.angle(xi[1])
    okd &= abs(np.exp(1j*m1)-np.exp(1j*(ga-ph/2)))<1e-9                # marker angles
    okd &= abs(np.exp(1j*m2)-np.exp(1j*(ga+ph/2)))<1e-9
    okd &= abs(np.exp(1j*(m2-m1))-np.exp(1j*ph))<1e-9                  # difference = phi
    # faithfulness: xi -> -xi turns BOTH markers by pi (oriented: distinct)
    okd &= abs(np.exp(1j*np.angle(-xi[0]))+np.exp(1j*m1))<1e-9
check("P0b dihedral construction: bisector tilts theta/2 & pi/2-theta/2; apparent "
      "radii cos/sin(theta/2); marker angles gamma-+phi/2; -xi turns markers by pi",okd)

# ---- P1b: rhombus reading of Theorem 1 (added 2026-07-13) ----
okr=True; okrP=True
for _ in range(400):
    ph, ps = rand_spinor(), rand_spinor()
    a, b = bloch(ph), bloch(ps)
    s, V = bilinears(ph, ps)
    okr &= abs(abs(s)-np.linalg.norm(a+b)/2)<1e-10
    okr &= abs(np.linalg.norm(a+b)**2+np.linalg.norm(a-b)**2-4)<1e-10
    ps2=ps*np.exp(-1j*np.angle(s)) if abs(s)>1e-12 else ps
    s2,V2=bilinears(ph,ps2)
    okrP &= abs(np.real(s2)-np.linalg.norm(a+b)/2)<1e-10
    okrP &= abs(np.linalg.norm(np.imag(V2))-np.linalg.norm(a-b)/2)<1e-10
check("P1b rhombus: |s|=|a+b|/2; unitarity = parallelogram law (400 pairs)",okr)
check("P1b geodesic transporter components = half-diagonals",okrP)

# ---- P1c: decorated rhombus (added 2026-07-13) ----
okc=True
for _ in range(400):
    ph, ps = rand_spinor(), rand_spinor()
    a=bloch(ph); chi=rng.uniform(0,4*np.pi)
    asig=sum(a[k]*sig[k] for k in range(3))
    R=np.cos(chi/2)*I2-1j*np.sin(chi/2)*asig
    okc &= np.allclose(R@ph,np.exp(-1j*chi/2)*ph,atol=1e-10)   # twist dictionary
    okc &= abs(np.linalg.norm(ph+ps)**2+np.linalg.norm(ph-ps)**2-4)<1e-10
    s,_=bilinears(ph,ps)
    Re=(np.linalg.norm(ph+ps)**2-np.linalg.norm(ph-ps)**2)/4
    Im=(np.linalg.norm(ph-1j*ps)**2-np.linalg.norm(ph+1j*ps)**2)/4
    okc &= abs((Re+1j*Im)-s)<1e-10                             # polarization
check("P1c decorated rhombus: twist=e^{-i chi/2}; C^2 parallelogram; "
      "four diagonals -> full complex overlap",okc)

# =====================================================================
print("="*70); print("PART 2: tilt & angle laws + rival-law discrimination"); print("="*70)
def pancharatnam_pair(theta_ab):
    """random pair with prescribed Bloch angle, in-phase representatives"""
    ph = rand_spinor(); a = bloch(ph)
    # random unit vector at angle theta_ab from a
    t = rng.standard_normal(3); t -= (t@a)*a; t /= np.linalg.norm(t)
    bvec = np.cos(theta_ab)*a + np.sin(theta_ab)*t
    thb = np.arccos(np.clip(bvec[2],-1,1)); phb = np.arctan2(bvec[1],bvec[0])
    ps = spinor(thb, phb, 0.0)
    ov = ph.conj()@ps
    ps = ps*np.exp(-1j*np.angle(ov))          # enforce s in R_{>0}
    return ph, ps, a, bvec

max_tilt_err, max_ang_err, max_pencil = 0,0,0
rival_gap_generic, lawful_gap_generic = 0, 0
for trial in range(400):
    Th = rng.uniform(0.05, np.pi-0.05)
    beta = rng.uniform(-1.4, 1.4)             # avoid tan poles
    ph, ps, a, b = pancharatnam_pair(Th)
    g0 = transporter(ph, ps)
    gb = g0 @ su2_exp(beta, a)
    c0, c = c0_c(gb)
    n0 = np.cross(a,b); n0 /= np.linalg.norm(n0)
    # tilt: angle between axis and hinge direction
    para = abs(c@n0); perp = np.linalg.norm(c - (c@n0)*n0)
    delta = np.arctan2(perp, para)
    pred  = np.arctan(abs(np.tan(beta))/np.sin(Th/2))
    rival = np.arctan(abs(np.tan(beta))/np.cos(Th/2))
    max_tilt_err = max(max_tilt_err, abs(delta-pred))
    lawful_gap_generic = max(lawful_gap_generic, abs(delta-pred))
    rival_gap_generic  = max(rival_gap_generic,  abs(delta-rival))
    max_ang_err = max(max_ang_err, abs(c0 - np.cos(Th/2)*np.cos(beta)))
    max_pencil  = max(max_pencil, abs(c@(a-b)))
check("P2 tilt law tan(d)=tan(b)/sin(Th/2) (400 random (b,Th))",
      max_tilt_err < 1e-9, f"max err={max_tilt_err:.2e}")
check("P2 angle law cos(Th_b/2)=cos(Th/2)cos(b)",
      max_ang_err < 1e-10, f"max err={max_ang_err:.2e}")
check("P2 pencil holds along whole U(1) family", max_pencil < 1e-10, f"max={max_pencil:.2e}")
check("P2 rival law (cos in denominator) is EXCLUDED",
      rival_gap_generic > 0.05, f"rival max dev={rival_gap_generic:.3f} rad vs lawful {lawful_gap_generic:.2e}")

# divergence unit test: Theta_ab -> 0
print("-- divergence check (Theta_ab -> 0, beta = 0.2): delta -> pi/2 --")
div_ok = True
prev = 0
for Th in [0.5, 0.1, 0.02, 0.004]:
    ph, ps, a, b = pancharatnam_pair(Th)
    gb = transporter(ph,ps) @ su2_exp(0.2, a)
    _, c = c0_c(gb)
    n0 = np.cross(a,b); n0/=np.linalg.norm(n0)
    delta = np.arctan2(np.linalg.norm(c-(c@n0)*n0), abs(c@n0))
    pred = np.arctan(np.tan(0.2)/np.sin(Th/2))
    print(f"   Th={Th:7.3f}  delta={delta:.6f}  law={pred:.6f}  (pi/2={np.pi/2:.6f})")
    div_ok &= abs(delta-pred) < 1e-8 and delta > prev
    prev = delta
check("P2 1/sin divergence: delta -> pi/2 monotonically, law tracks", div_ok)

# =====================================================================
print("="*70); print("PART 3: hinge trichotomy + midpoint factorization"); print("="*70)
tri_ok = True
for _ in range(500):
    ph, ps = rand_spinor(), rand_spinor()
    a, b = bloch(ph), bloch(ps)
    if np.linalg.norm(np.cross(a,b)) < 1e-3: continue
    s, V = bilinears(ph, ps)
    c0, c = c0_c(transporter(ph, ps))
    n0 = np.cross(a,b); n0/=np.linalg.norm(n0)
    on_hinge = np.linalg.norm(c - (c@n0)*n0) < 1e-9
    tri_ok &= (abs(np.imag(s)) > 1e-9) == (not on_hinge)   # (i)<->(ii)
tri_ok2 = True
for _ in range(300):
    Th = rng.uniform(0.1, np.pi-0.1)
    ph, ps, a, b = pancharatnam_pair(Th)
    for sign in (+1,-1):
        s, V = bilinears(ph, sign*ps)
        c0, c = c0_c(transporter(ph, sign*ps))
        n0 = np.cross(a,b); n0/=np.linalg.norm(n0)
        # eq:hingedata
        tri_ok2 &= np.allclose(c, -s*np.tan(Th/2)*n0, atol=1e-9)
        tri_ok2 &= abs(c0 - s) < 1e-10 and abs(abs(s)-np.cos(Th/2)) < 1e-10
        # oriented axis for s>0 is +n0
        if sign>0:
            tri_ok2 &= np.allclose(-c/np.linalg.norm(c), n0, atol=1e-9)
check("P3 trichotomy (i)<->(ii): Im s != 0 iff axis off hinge (500 random)", tri_ok)
check("P3 hinge data eq.(hingedata) incl. s<0 branch and oriented axis", tri_ok2)

mid_ok = True
for _ in range(500):
    ph, ps = rand_spinor(), rand_spinor()
    if np.linalg.norm(ph+ps) < 1e-3: continue
    mu = (ph+ps)/np.linalg.norm(ph+ps)
    h = transporter(ph, mu)
    mid_ok &= np.allclose(h@h, transporter(ph, ps), atol=1e-10)
check("P3 midpoint factorization g = h^2 (500 random)", mid_ok)

# =====================================================================
print("="*70); print("PART 4: Lorentzian sector"); print("="*70)
eps = np.array([[0,1],[-1,0]],dtype=complex)      # <x,y> = x^T eps y = x0 y1 - x1 y0
def brk(x,y): return x@eps@y
def rand_frame():
    o = rng.standard_normal(2)+1j*rng.standard_normal(2)
    i = rng.standard_normal(2)+1j*rng.standard_normal(2)
    return o, i/brk(o,i)
def dyad_transporter(o,i,op,ip_):
    # g = -o' <i, .> + i' <o, .> ; columns from action on e0,e1
    col0 = -op*brk(i,np.array([1,0])) + ip_*brk(o,np.array([1,0]))
    col1 = -op*brk(i,np.array([0,1])) + ip_*brk(o,np.array([0,1]))
    return np.column_stack([col0,col1])

fr_ok, det_max = True, 0
for _ in range(500):
    o,i = rand_frame(); op,ip_ = rand_frame()
    g = dyad_transporter(o,i,op,ip_)
    fr_ok &= np.allclose(g@o,op,atol=1e-9) and np.allclose(g@i,ip_,atol=1e-9)
    det_max = max(det_max, abs(np.linalg.det(g)-1))
check("P4 dyad transporter: g(o)=o', g(i)=i', det g = 1 (500 frames)",
      fr_ok and det_max<1e-9, f"max |det-1|={det_max:.2e}")

# bracket violation must fail loudly
viol_ok = True
for _ in range(200):
    o,i = rand_frame(); op,ip_ = rand_frame()
    lam = 1.0 + abs(rng.standard_normal())+0.3
    g = dyad_transporter(o,i,op,lam*ip_)          # bracket mismatch by lam
    viol_ok &= abs(np.linalg.det(g)-lam) < 1e-8   # det = ratio of brackets != 1
check("P4 bracket violation -> det g = <o',i'>/<o,i> != 1 (fails loudly)", viol_ok)

# flagpoles future-pointing and null; invariance of future cone
sigbar = [I2]+[s for s in sig]
def flagpole(psi):
    return np.real(np.array([psi.conj()@(sb@psi) for sb in sigbar]))
fp_ok = True
eta = np.diag([1.,-1,-1,-1])
for _ in range(500):
    psi = rng.standard_normal(2)+1j*rng.standard_normal(2)
    u = flagpole(psi)
    fp_ok &= u[0] > 0 and abs(u@eta@u) < 1e-9*max(1,u[0]**2)
check("P4 flagpoles null and future-pointing (500 random spinors)", fp_ok)

# Lambda^0_0 >= 1 for random SL(2,C); future timelike stays future
def rand_sl2c():
    m = rng.standard_normal((2,2))+1j*rng.standard_normal((2,2))
    return m/np.sqrt(np.linalg.det(m))
def lorentz_of(g):
    sig4  = [I2]+[s for s in sig]
    L = np.zeros((4,4))
    for nu in range(4):
        M = g@sig4[nu]@g.conj().T
        for mu in range(4):
            L[mu,nu] = np.real(np.trace(sigbar[mu].conj().T@M))/2
    return L
lam_min, fut_ok = np.inf, True
for _ in range(500):
    L = lorentz_of(rand_sl2c())
    lam_min = min(lam_min, L[0,0])
    v = np.array([1.,0,0,0]); w = L@v
    fut_ok &= w[0] >= 1-1e-9
check("P4 random SL(2,C): Lambda^0_0 >= 1, future cone preserved",
      lam_min >= 1-1e-9 and fut_ok, f"min Lambda^0_0 = {lam_min:.6f}")

# no square root of -N_b in SL(2,C); GL root exists with det = -1
b = 0.7+0.3j
Nb = np.array([[1,b],[0,1]],dtype=complex)
h_gl = 1j*np.array([[1,b/2],[0,1]],dtype=complex)
sq_ok = np.allclose(h_gl@h_gl, -Nb, atol=TOL) and abs(np.linalg.det(h_gl)+1)<TOL
# exhaustive check in SL(2,C): parametrize h with h^2=-Nb constraints ->
# Cayley-Hamilton: h^2 = tr(h) h - det(h) I ; det h = 1 -> h = ((-Nb)+I)/tr(h)
# requires (-Nb + I) proportional to an SL matrix with trace t and t^2 = tr(-Nb)+2 = 0
t2 = np.trace(-Nb)+2      # must equal tr(h)^2 ; here = 0 -> tr h = 0 -> h^2 = -I != -Nb
check("P4 no sqrt of -N_b in SL(2,C): Cayley-Hamilton forces tr(h)=0, h^2=-I != -N_b; "
      "GL root exists with det=-1", sq_ok and abs(t2)<TOL)

# =====================================================================

# ---- T-32: endpoint covariance eq:endpointcov (r25) ----
# (h0 phi)^c = h0 phi^c for h0 in SU(2)  [eps hbar = h eps on SU(2)],
# g(h0 phi, h1 psi) = h1 g(phi,psi) h0^{-1};  uniqueness form: h1 g h0^-1 carries h0 phi -> h1 psi.
# NEGATIVE CONTROL (G-NONE): for h in SL(2,C)\SU(2) the conjugation identity FAILS, so the
# SU(2) hypothesis is load-bearing and this gate can fail.
def _su2():
    q=rng.standard_normal(4); q/=np.linalg.norm(q)
    return q[0]*I2+1j*(q[1]*sig[0]+q[2]*sig[1]+q[3]*sig[2])
def _sl2c_nonunitary():
    X=rng.standard_normal((2,2))+1j*rng.standard_normal((2,2)); X/=np.sqrt(np.linalg.det(X))
    return X
ok32=True; nonunitary_fail=0
for _ in range(300):
    ph,ps=rand_spinor(),rand_spinor(); h0,h1=_su2(),_su2()
    ok32 &= np.allclose(h0@h0.conj().T,I2,atol=1e-12) and abs(np.linalg.det(h0)-1)<1e-12
    ok32 &= np.allclose(conj_spinor(h0@ph), h0@conj_spinor(ph), atol=1e-12)
    g=transporter(ph,ps); g2=transporter(h0@ph,h1@ps)
    ok32 &= np.allclose(g2, h1@g@np.linalg.inv(h0), atol=1e-12)
    ok32 &= np.allclose((h1@g@np.linalg.inv(h0))@(h0@ph), h1@ps, atol=1e-12)
    h=_sl2c_nonunitary()
    if not np.allclose(conj_spinor(h@ph), h@conj_spinor(ph), atol=1e-8): nonunitary_fail+=1
ok32 &= nonunitary_fail>=290          # identity is genuinely an SU(2) fact
check("T-32 endpoint covariance: (h0 phi)^c = h0 phi^c on SU(2); g(h0 phi,h1 psi) = h1 g h0^-1 "
      "(300 random); NEGATIVE CONTROL: conjugation identity fails for non-unitary SL(2,C)",
      ok32, f"non-unitary failures {nonunitary_fail}/300")

print("="*70)
fails = [n for n,ok,_ in results if not ok]
print(f"SUMMARY: {len(results)-len(fails)}/{len(results)} PASS" +
      (f"  FAILURES: {fails}" if fails else "  -- all green"))
import sys; sys.exit(1 if fails else 0)
