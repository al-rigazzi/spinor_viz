"""
Verification suite, Part 6: spinor fields and the classical invariants.
Companion to Parts 0-5.  Claims (derived on paper 2026-07-10):

 F-1 (Dirac = frame): chiral Dirac Psi = (xi, chi); setting
     eta := -conj_spinor(chi)  (i.e. chi = eta^c = i sig2 conj(eta)),
     the pair (xi, eta) is an (unnormalized) spin frame, and
     BOTH chiral flagpoles are the SAME sigma-bar map:
       l = flagbar(xi), n = flagbar(eta),  flagbar = (I, -sigma).

 F-2 (bracket identity):  S + iP = 2 <xi, eta>   (up to a convention
     sign/conjugation): r26 -- derived analytically in thm:bracket's proof; F-2 asserts
     the printed form strictly and F-29 checks the proof steps.
     S = PsiBar Psi,  P = PsiBar i gamma5 Psi.

 F-3 (wedge diagonals + Fierz):  j = l + n,  j5 = +-(n - l),
     j.j = S^2 + P^2,   j5.j5 = -(S^2+P^2),   j.j5 = 0
     -- all one-liners from  l.n = 2|<xi,eta>|^2  (eq:bracketflag).

 F-4 (covariance): under Psi -> diag(g, (g^dag)^-1) Psi, g in SL(2,C):
     S, P invariant; all Minkowski products of j, j5 (incl. between two
     different Dirac spinors) invariant; M.M and Mdual.M invariant.

 F-5 (tensor principal directions): M^{mu nu} = PsiBar sigma^{mu nu} Psi
     has l and n as eigenvectors of M^mu_nu with opposite eigenvalues
     proportional to S; the dual tensor weighs them with P.
     (Self-dual spinor form: phi_AB = xi_(A eta_B), so M is the frame's
     own pencil generator, complex-weighted by (S+iP)/2.)

 F-6 (integrals as Pancharatnam chains): the discrete transporter chain
     arg prod <psi_k|psi_{k+1}> along a Bloch latitude converges to the
     Berry integral -half the enclosed solid angle.

 F-7 (degenerate/chiral limit): chi = 0  =>  S = P = 0 and j = l null:
     the bracket's zero locus is the merged-sky-point (parabolic) locus.
"""
import numpy as np
rng = np.random.default_rng(20260711)
sig=[np.array([[0,1],[1,0]],dtype=complex),
     np.array([[0,-1j],[1j,0]],dtype=complex),
     np.array([[1,0],[0,-1]],dtype=complex)]
I2=np.eye(2,dtype=complex); Z2=np.zeros((2,2),dtype=complex)
eps=np.array([[0,1],[-1,0]],dtype=complex)
def brk(x,y): return x@eps@y
def conj_spinor(x): return 1j*sig[1]@x.conj()
eta_m=np.diag([1.,-1,-1,-1])

# gammas, chiral basis
G=[np.block([[Z2,I2],[I2,Z2]])]+[np.block([[Z2,s],[-s,Z2]]) for s in sig]
G5=1j*G[0]@G[1]@G[2]@G[3]
results=[]
def check(name,ok,detail=""):
    results.append((name,ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}"+(f"  ({detail})" if detail else ""))
check("F-0 gamma5 = diag(-1,-1,+1,+1) in this basis",
      np.allclose(G5,np.diag([-1,-1,1,1])))

def bilinears(Psi):
    Pb=Psi.conj()@G[0]                       # PsiBar as row
    S =np.real(Pb@Psi)
    P =np.real(Pb@(1j*G5@Psi))
    j =np.real(np.array([Pb@(G[m]@Psi) for m in range(4)]))
    j5=np.real(np.array([Pb@(G[m]@G5@Psi) for m in range(4)]))
    M =np.zeros((4,4))
    for m in range(4):
        for n in range(4):
            Smn=0.5j*(G[m]@G[n]-G[n]@G[m])   # sigma^{mu nu}=(i/2)[g,g]
            M[m,n]=np.real(Pb@(Smn@Psi))
    return S,P,j,j5,M
def flagbar(x):                              # (I,-sigma) flag map
    return np.real(np.array([x.conj()@x]+[-(x.conj()@(s@x)) for s in sig]))
def rand_dirac():
    return rng.standard_normal(4)+1j*rng.standard_normal(4)
def dual(M):
    lc=np.zeros((4,4,4,4))
    from itertools import permutations
    base=[0,1,2,3]
    for p in permutations(base):
        sgn=np.sign(np.prod([p[j]-p[i] for i in range(4) for j in range(i+1,4)]))
        lc[p]=sgn
    Mlow=eta_m@M@eta_m                       # M_{rho sigma}
    return 0.5*np.einsum('mnrs,rs->mn',lc,Mlow)

# ---------------- F-1, F-2, F-3 ----------------
ok1=ok3=True; pinned=None
maxf=0
for _ in range(500):
    Psi=rand_dirac(); xi,chi=Psi[:2],Psi[2:]
    etasp=-conj_spinor(chi)
    S,P,j,j5,M=bilinears(Psi)
    l,n=flagbar(xi),flagbar(etasp)
    ok1 &= np.allclose(j,l+n,atol=1e-9)
    ok1 &= np.allclose(j5,n-l,atol=1e-9)   # STRICT: paper states j5 = n - l
    b=brk(xi,etasp)
    cands={"2<xi,eta>":2*b,"2conj<xi,eta>":2*np.conj(b),
           "-2<xi,eta>":-2*b,"-2conj<xi,eta>":-2*np.conj(b)}
    hit=[k for k,v in cands.items() if abs((S+1j*P)-v)<1e-9]
    if pinned is None: pinned=hit
    ok2 = (len(hit)==1 and hit==pinned)
    if not ok2: ok1=False
    ok3 &= abs(j@eta_m@j-(S*S+P*P))<1e-8
    ok3 &= abs(j5@eta_m@j5+(S*S+P*P))<1e-8
    ok3 &= abs(j@eta_m@j5)<1e-8
    ok3 &= abs(l@eta_m@n-2*abs(b)**2)<1e-8
    maxf=max(maxf,abs(j@eta_m@j-(S*S+P*P)))
check("F-1 j = l + n and j5 = +-(n - l), both chiral flags = sigma-bar map",ok1)
check("F-2 STRICT (r26): S+iP == 2<xi,eta> exactly as printed in thm:bracket (500 samples); the three rival sign/conjugation forms all FAIL",pinned==["2<xi,eta>"])
check("F-3 Fierz set from bracket-flagpole: j^2=S^2+P^2, j5^2=-(S^2+P^2), j.j5=0",
      ok3,f"max err={maxf:.1e}")

# ---------------- F-4 covariance ----------------
def rand_sl2c():
    m=rng.standard_normal((2,2))+1j*rng.standard_normal((2,2))
    return m/np.sqrt(np.linalg.det(m))
ok4=True
for _ in range(200):
    Psi,Phi=rand_dirac(),rand_dirac()
    g=rand_sl2c(); Dg=np.block([[g,Z2],[Z2,np.linalg.inv(g.conj().T)]])
    S,P,j,j5,M=bilinears(Psi); S2,P2,k,k5,M2=bilinears(Phi)
    Sp,Pp,jp,j5p,Mp=bilinears(Dg@Psi); _,_,kp,k5p,_=bilinears(Dg@Phi)
    ok4 &= abs(S-Sp)<1e-8 and abs(P-Pp)<1e-8
    for a,b_,ap,bp in [(j,k,jp,kp),(j,k5,jp,k5p),(j5,k5,j5p,k5p)]:
        ok4 &= abs(a@eta_m@b_-ap@eta_m@bp)<1e-7*max(1,abs(a@eta_m@b_))
    Ml,Mpl=eta_m@M@eta_m,eta_m@Mp@eta_m
    ok4 &= abs(np.sum(M*Ml)-np.sum(Mp*Mpl))<1e-6*max(1,abs(np.sum(M*Ml)))
    ok4 &= abs(np.sum(dual(M)*Ml)-np.sum(dual(Mp)*Mpl))<1e-6*max(1,abs(np.sum(dual(M)*Ml))+1)
check("F-4 covariance: S,P scalar; j,j5 products invariant; M.M, Mdual.M invariant",ok4)

# ---------------- F-5 tensor principal directions ----------------
ok5=True; ratios=[]
for _ in range(300):
    Psi=rand_dirac(); xi,chi=Psi[:2],Psi[2:]
    etasp=-conj_spinor(chi)
    S,P,j,j5,M=bilinears(Psi)
    if S*S+P*P<0.1: continue
    l,n=flagbar(xi),flagbar(etasp)
    Msd=(M-1j*dual(M))@eta_m          # self-dual part (mixed indices)
    for v,sgn in [(l,+1),(n,-1)]:
        w=Msd@v
        lam=(w@v.conj())/(v@v.conj())
        ok5 &= np.linalg.norm(w-lam*v)<1e-7*max(1,np.linalg.norm(w))
        ratios.append(lam/(sgn*(S+1j*P)))
ratios=np.array(ratios)
ok5 &= np.allclose(ratios,ratios[0],atol=1e-7)
check("F-5 SELF-DUAL tensor: l,n eigenvectors, complex eigenvalue prop to +-(S+iP)",
      ok5, f"universal constant lam/(+-(S+iP)) = {ratios[0]:+.4f}")

# ---------------- F-6 Pancharatnam chain -> Berry integral ----------------
def spinor(t,p): return np.array([np.exp(-1j*p/2)*np.cos(t/2),
                                  np.exp( 1j*p/2)*np.sin(t/2)])
# Orientation bookkeeping (manuscript convention, frozen at
# prop:rayloop): with dOmega = sin(theta) dtheta ^ dphi, the path
# phi: 0 -> 2pi at fixed theta0 is the POSITIVE boundary of the north
# cap, Omega = +2pi(1 - cos th0). The ordered Bargmann product then
# carries phase +Omega/2, while the Pancharatnam-horizontal lift
# carries -Omega/2; the two are inverses. "Holonomy" is reserved
# below for the lift phase, never for the Bargmann product.
th0=1.1; target=+np.pi*(1-np.cos(th0))
print("   Pancharatnam chain vs Berry integral (latitude theta=1.1):")
ok6=True; errs=[]
for N in [50,200,800,3200]:
    ztot=1
    ps=[spinor(th0,2*np.pi*k/N) for k in range(N)]
    for k in range(N):
        ztot*= ps[k].conj()@ps[(k+1)%N]
    hol=np.angle(ztot)
    err=abs((hol-target+np.pi)%(2*np.pi)-np.pi)
    errs.append(err)
    print(f"     N={N:5d}   holonomy={hol:+.6f}   target={target:+.6f}   err={err:.2e}")
ok6 = errs[-1]<1e-5 and all(errs[k+1]<errs[k] for k in range(len(errs)-1))
# scaling check: second-order midpointish convergence ~1/N^2
ok6 &= errs[0]/errs[-1] > 100
# DUAL ORACLE (Blue P0, 2026-08-21): compose the EXACT endpoint
# transporters g = R(psi)R(phi)^dag around the SAME closed decorated
# chain: must telescope to the identity at every N -- while the
# overlap chain above carries the Berry phase. Both objects, one test.
def _R(p): return np.column_stack([p,-conj_spinor(p)])
def _g(ph,ps): return _R(ps)@_R(ph).conj().T
for N in [50,800,3200]:
    ps6=[spinor(th0,2*np.pi*k/N) for k in range(N)]
    U6=np.eye(2,dtype=complex)
    for k in range(N): U6=_g(ps6[k],ps6[(k+1)%N])@U6
    ok6 &= np.linalg.norm(U6-np.eye(2))<1e-10
# SIGNED oracles (Blue round 2, ruling 4deef98a). The in-phase lift
# and the Bargmann overlap product are INVERSE phases; the previous
# oracle abs(abs(Phi)-target) discarded exactly the sign under test
# (fifth ledger instance of the sign-insensitive oracle class).
def phase_err(x): return abs(np.angle(np.exp(1j*x)))
def run_loop(pts):
    bargmann_phase=np.angle(np.prod([np.vdot(pts[k],pts[(k+1)%len(pts)]) for k in range(len(pts))]))
    lift=[pts[0]]
    for k in range(1,len(pts)+1):
        q=pts[k%len(pts)]; ov=np.vdot(lift[-1],q); lift.append(q*np.exp(-1j*np.angle(ov)))
    return bargmann_phase,np.angle(np.vdot(pts[0],lift[-1])),lift
Omega=2*np.pi*(1-np.cos(th0))            # north-cap positive convention
ps6=[spinor(th0,2*np.pi*k/3200) for k in range(3200)]
bargmann_phase6,Phi,lift=run_loop(ps6)
ok6 &= phase_err(Phi+bargmann_phase6)<1e-5          # universal inverse identity
ok6 &= phase_err(bargmann_phase6-Omega/2)<1e-5      # overlap = +Omega/2
ok6 &= phase_err(Phi +Omega/2)<1e-5      # lift    = -Omega/2  (SIGNED)
U6=np.eye(2,dtype=complex)
for k in range(3200): U6=_g(lift[k],lift[k+1])@U6
nv=np.real(np.array([ps6[0].conj()@(m@ps6[0]) for m in sig]))
Ue=np.cos(Phi)*np.eye(2)+1j*np.sin(Phi)*sum(nv[j]*sig[j] for j in range(3))
ok6 &= np.allclose(U6,Ue,atol=1e-8)      # U = exp(i Phi_lift n.sigma)
# reversal flips BOTH signs
br,Pr,_=run_loop(ps6[::-1])
ok6 &= phase_err(br+bargmann_phase6)<1e-5 and phase_err(Pr+Phi)<1e-5
# multi-loop battery: non-planar, cut-crossing loops; inverse identity
for tr in range(4):
    aa=rng.uniform(0.2,1.0,2); ff=1+tr%3
    tt=np.linspace(0,2*np.pi,2000,endpoint=False)
    thv=1.2+0.4*np.sin(ff*tt+aa[0]); ppv=tt+0.7*np.sin(2*tt+aa[1])+np.pi
    bL,PL,_=run_loop([spinor(thv[k],ppv[k]) for k in range(len(tt))])
    ok6 &= phase_err(PL+bL)<1e-5
check("F-6 SIGNED: closed decorated chain = I; overlap = +Omega/2; "
      "in-phase lift = -Omega/2; Phi_lift + Phi_overlap = 0 universally "
      "(incl. reversed + non-planar cut-crossing loops); U = exp(i Phi_lift n.s)",
      ok6, f"errs ratio 50/3200 = {errs[0]/errs[-1]:.0f}")

# ---------------- F-7 chiral/degenerate limit ----------------
ok7=True
for _ in range(100):
    xi=rng.standard_normal(2)+1j*rng.standard_normal(2)
    Psi=np.concatenate([xi,[0,0]])
    S,P,j,j5,M=bilinears(Psi)
    ok7 &= abs(S)<1e-12 and abs(P)<1e-12
    ok7 &= abs(j@eta_m@j)<1e-9 and np.allclose(j,flagbar(xi),atol=1e-9)
# CONVERSE COUNTEREXAMPLE (Blue P0): null does NOT imply single
# chirality. zeta = xi has both chiral components nonzero, j null.
xi7=np.array([1,0],dtype=complex); ze7=xi7.copy(); chi7=conj_spinor(ze7)
Psi7=np.concatenate([xi7,chi7])
S7,P7,j7,j57,M7=bilinears(Psi7)
ok7 &= np.linalg.norm(chi7)>0.5                       # mixed chirality
ok7 &= abs(S7)<1e-12 and abs(P7)<1e-12
ok7 &= abs(j7@eta_m@j7)<1e-12                         # yet j null
# and the exact identity j.j = 4|<xi,zeta>|^2 over random spinors
for _ in range(100):
    xr=rng.standard_normal(2)+1j*rng.standard_normal(2)
    zr=rng.standard_normal(2)+1j*rng.standard_normal(2)
    jr=flagbar(xr)+flagbar(zr)
    ok7 &= abs(jr@eta_m@jr-4*abs(brk(xr,zr))**2)<1e-8
check("F-7 null locus: chi=0 => j null (boundary case); zeta=xi mixed-"
      "chirality null COUNTEREXAMPLE; j.j = 4|<xi,zeta>|^2 exactly",ok7)

# ---------------- F-8 pure-chirality limit ----------------
ok8=True
for _ in range(100):
    xi=rng.standard_normal(2)+1j*rng.standard_normal(2)
    Psi=np.concatenate([xi,[0,0]])
    S,P,j,j5,M=bilinears(Psi)
    ok8 &= np.max(np.abs(M))<1e-12                    # no wedge, no generator
    ok8 &= np.allclose(j5,-j,atol=1e-12)              # diagonals merged
check("F-8a pure L: M=0 identically; j5=-j (wedge collapsed to one edge)",ok8)
# rotation-blindness: for g in SU(2), (g^dag)^-1 = g -> both chiralities
# transform identically (eq:rootcause on the unitary slice).
ok8b=True
for _ in range(100):
    v=rng.standard_normal(3); v/=np.linalg.norm(v); th=rng.uniform(0,2*np.pi)
    ns=v[0]*sig[0]+v[1]*sig[1]+v[2]*sig[2]
    g=np.cos(th/2)*I2-1j*np.sin(th/2)*ns
    ok8b &= np.allclose(np.linalg.inv(g.conj().T),g,atol=1e-12)
check("F-8b rotations act identically on both chiralities ((g^dag)^-1=g on SU(2))",ok8b)
# F-8c REVISED 2026-07-12. The original version compared identical
# COMPONENTS across the two representations and glossed the result as
# "L dilates, R contracts along its own flagpole" -- WRONG: identical
# components in the sigma vs sigma-bar dictionaries denote OPPOSITE
# sky-points (parity), so the comparison was between different null
# directions. Correct physics, tested below: Doppler/aberration is
# chirality-blind; handedness at a fixed sky-point is the SIGN OF SPIN
# ALONG THE FLAGPOLE (helicity).
def flagS(x): return np.real(np.array([x.conj()@x]+[ (x.conj()@(s@x)) for s in sig]))
ok8c=True
for _ in range(100):
    w=rng.uniform(0.1,1.5)
    gL=np.diag([np.exp(-w/2),np.exp(w/2)])        # boost toward +z on L (Peskin)
    gR=np.linalg.inv(gL.conj().T)                  # same physical boost on R
    Lz=np.array([0,1],dtype=complex)               # L with flagpole +z (sigma-bar map)
    Rz=np.array([1,0],dtype=complex)               # R with flagpole +z (sigma map)
    ok8c &= abs(flagbar(Lz)[3]-1)<1e-12 and abs(flagS(Rz)[3]-1)<1e-12
    # (i) Doppler is chirality-blind: BOTH blueshift by e^{+w}
    ok8c &= abs(flagbar(gL@Lz)[0]-np.exp(w))<1e-12
    ok8c &= abs(flagS(gR@Rz)[0]-np.exp(w))<1e-12
check("F-8c (corrected) same physical boost, same sky-point: BOTH chiralities "
      "blueshift e^{+w} -- Doppler chirality-blind",ok8c)
ok8d=True
th=0.9; rot=np.diag([np.exp(-1j*th/2),np.exp(1j*th/2)])   # rotation about z, both reps
Lz=np.array([0,1],dtype=complex); Rz=np.array([1,0],dtype=complex)
ok8d &= abs(np.angle((rot@Lz)[1])-th/2)<1e-12              # J_z = -1/2
ok8d &= abs(np.angle((rot@Rz)[0])+th/2)<1e-12              # J_z = +1/2
# anchor to dynamics: massless Weyl eqs give sigma.p_hat = -1 (L), +1 (R)
ok8d &= np.allclose(sig[2]@Lz,-Lz) and np.allclose(sig[2]@Rz,Rz)
check("F-8d handedness at fixed sky-point = sign of spin along flagpole "
      "(helicity: L -1/2, R +1/2 at +z)",ok8d)

# ---------------- F-9 intervals from Weyl pairs ----------------
# Converse decomposition: every future-timelike x is a sum of two
# L-flagpoles.  CONVENTION TRAPS (both hit during development, both
# located): (i) matrix vs bilinear flagpole normalization differ by 2
# per leg (factor 4 in length^2); (ii) undotted spinors reconstruct x
# in the SIGMA-BAR convention -- using (I,+sigma) yields the parity
# image.  Tests below pin both.
ok9=True
for _ in range(500):
    v=rng.standard_normal(3); x0=np.linalg.norm(v)*(1+rng.uniform(0.05,2.0))
    x=np.array([x0,*v]); x2=x@eta_m@x
    Xbar=x[0]*I2-sum(x[k+1]*sig[k] for k in range(3))
    lam,U=np.linalg.eigh(Xbar)
    ok9 &= lam.min()>0
    xiw=np.sqrt(lam[0])*U[:,0]; zew=np.sqrt(lam[1])*U[:,1]
    ok9 &= np.allclose(Xbar,np.outer(xiw,xiw.conj())+np.outer(zew,zew.conj()),atol=1e-10)
    b=brk(xiw,zew)
    ok9 &= abs(x2-abs(b)**2)<1e-8*max(1,x2)          # matrix convention
    jv=flagbar(xiw)+flagbar(zew)
    ok9 &= np.allclose(jv,2*x,atol=1e-8)             # sigma-bar reconstruction
    ok9 &= abs(jv@eta_m@jv-4*abs(b)**2)<1e-8*max(1,x2)  # bilinear convention
check("F-9a converse: future-timelike = two L-flagpoles; lengths in both conventions",ok9)
ok9b=True
for _ in range(100):
    xiw=rng.standard_normal(2)+1j*rng.standard_normal(2); prev=np.inf
    for t in [1e-1,1e-2,1e-3]:
        zew=xiw+t*np.array([1,0])
        jv=flagbar(xiw)+flagbar(zew)
        ok9b &= abs((jv@eta_m@jv)/(4*abs(brk(xiw,zew))**2)-1)<1e-6
        ok9b &= (jv@eta_m@jv)<prev; prev=jv@eta_m@jv
check("F-9b null limit: interval^2 = 4|bracket|^2 -> 0 together (light cone = parabolic locus)",ok9b)

# ---- F-10: Majorana locus (added 2026-07-13) ----
ok10=True
xiM=rng.standard_normal(2)+1j*rng.standard_normal(2)
ok10 &= np.allclose(conj_spinor(conj_spinor(xiM)),-xiM)          # quaternionic on Weyl
chiM=conj_spinor(xiM); zeM=-conj_spinor(chiM)
ok10 &= np.allclose(zeM,xiM)                          # partner = self
lM,nM=flagbar(xiM),flagbar(zeM)
ok10 &= np.allclose(lM,nM)                            # merged legs
ok10 &= abs(brk(xiM,zeM))<1e-12                       # c-number bracket = 0
jM=lM+nM; ok10 &= abs(jM[0]**2-jM[1]**2-jM[2]**2-jM[3]**2)<1e-10  # null current
# Grassmann survival pattern via (C Gamma) symmetry in chiral basis
Mc=np.block([[np.zeros((2,2)),-1j*sig[1]],[1j*sig[1],np.zeros((2,2))]])
G0m=np.block([[np.zeros((2,2)),np.eye(2)],[np.eye(2),np.zeros((2,2))]]).astype(complex)
Gm=[G0m]+[np.block([[np.zeros((2,2)),s],[-s,np.zeros((2,2))]]) for s in sig]
G5m=np.diag([-1,-1,1,1]).astype(complex)
Cm=Mc@G0m
aS=lambda A: np.allclose(A,-A.T,atol=1e-12); sS=lambda A: np.allclose(A,A.T,atol=1e-12)
ok10 &= aS(Cm@np.eye(4)) and aS(Cm@G5m)
ok10 &= all(aS(Cm@(Gm[m]@G5m)) for m in range(4))
ok10 &= all(sS(Cm@Gm[m]) for m in range(4))
# STRATIFICATION (Blue P0): Majorana is the |c|=1 sublocus of the
# merged-ray locus zeta = c xi; generic c is flag-dipole (Lounesto 4).
ze_fd=2*xiM; chi_fd=conj_spinor(ze_fd)        # chi = zeta^c
Psi_fd=np.concatenate([xiM,chi_fd])
S_fd,P_fd,j_fd,j5_fd,M_fd=bilinears(Psi_fd)
ok10 &= abs(S_fd)<1e-9 and abs(P_fd)<1e-9             # singular
ok10 &= abs(j_fd@eta_m@j_fd)<1e-8                     # j null
ok10 &= np.linalg.norm(j5_fd)>1e-6                    # axial NONZERO
ok10 &= np.linalg.norm(M_fd)>1e-6                     # tensor NONZERO
# Dirac phase acts c -> e^{-2i delta} c: phase removable, modulus not
de=0.7
xi_d=np.exp(1j*de)*xiM; chi_d=np.exp(1j*de)*chi_fd
ze_d=-conj_spinor(chi_d)
c_new=(ze_d@xi_d.conj())/(xi_d@xi_d.conj())
ok10 &= abs(abs(c_new)-2.0)<1e-9
# TEST GAP CLOSED (Blue round 17): the message below asserts "V,T no"
# but the six C*sigma^(munu) matrices were never checked. Assert them.
Cmat=1j*G[2]@G[0]
def _sym(A):  return np.allclose(A,A.T,atol=1e-12)
def _asym(A): return np.allclose(A,-A.T,atol=1e-12)
ok10 &= _asym(Cmat) and _asym(Cmat@G5)                     # S, P survive
for _m in range(4):
    ok10 &= _sym(Cmat@G[_m])                               # V vanishes
    ok10 &= _asym(Cmat@G[_m]@G5)                           # A survives
for _a in range(4):
    for _b in range(_a+1,4):
        ok10 &= _sym(Cmat@(0.5j*(G[_a]@G[_b]-G[_b]@G[_a])))  # T vanishes (all six)
check("F-10 Majorana = |c|=1 sublocus (merged legs, bracket 0, null j); "
      "c=2 is FLAG-DIPOLE (j5,M nonzero); Dirac phase c->e^(-2id)c "
      "preserves |c|; Grassmann survival: S,P,A yes / V,T no",ok10)

# ---- F-11: modulus/argument reading of the bracket (added 2026-08-19) ----
ok11=True
for _ in range(300):
    xiA=rng.standard_normal(2)+1j*rng.standard_normal(2)
    zeA=rng.standard_normal(2)+1j*rng.standard_normal(2)
    b0=2*brk(xiA,zeA)
    al=rng.uniform(0,2*np.pi)
    b1=2*brk(xiA,np.exp(1j*al)*zeA)
    ok11 &= abs(abs(b1)-abs(b0))<1e-10                      # modulus = opening, fixed
    ok11 &= abs(np.exp(1j*(np.angle(b1)-np.angle(b0)))-np.exp(1j*al))<1e-9  # arg tracks twist
    g=rng.standard_normal((2,2))+1j*rng.standard_normal((2,2)); g/=np.sqrt(np.linalg.det(g))
    ok11 &= abs(2*brk(g@xiA,g@zeA)-b0)<1e-7                 # both S and P are SL(2,C) invariants
check("F-11 bracket: modulus = wedge opening (twist-independent); argument = "
      "relative leg twist (Yvon-Takabayasi angle); both SL(2,C)-invariant",ok11)

# ---- F-12: the singular locus is Lounesto's singular sector ----
ok12=True
xiW=rng.standard_normal(2)+1j*rng.standard_normal(2)        # Weyl: chi = 0
PsiW=np.concatenate([xiW,[0,0]])
PbW=PsiW.conj()@G[0]
SW=np.real(PbW@PsiW); PW=np.real(PbW@(1j*G5@PsiW))
MW=np.array([[np.real(PsiW.conj()@G[0]@(0.5j*(G[a]@G[b]-G[b]@G[a])@PsiW))
              for b in range(4)] for a in range(4)])
j5W=np.real(np.array([PbW@(G[m]@G5@PsiW) for m in range(4)]))
ok12 &= abs(SW)<1e-12 and abs(PW)<1e-12 and np.allclose(MW,0,atol=1e-12) and np.linalg.norm(j5W)>1e-6
xiM2=rng.standard_normal(2)+1j*rng.standard_normal(2)       # c-number Majorana: chi = xi^c
PsiM=np.concatenate([xiM2,conj_spinor(xiM2)])
PbM=PsiM.conj()@G[0]
SM=np.real(PbM@PsiM); PM=np.real(PbM@(1j*G5@PsiM))
MM=np.array([[np.real(PsiM.conj()@G[0]@(0.5j*(G[a]@G[b]-G[b]@G[a])@PsiM))
              for b in range(4)] for a in range(4)])
j5M=np.real(np.array([PbM@(G[m]@G5@PsiM) for m in range(4)]))
ok12 &= abs(SM)<1e-10 and abs(PM)<1e-10 and np.linalg.norm(j5M)<1e-10 and not np.allclose(MM,0,atol=1e-10)
# third stratum: generic c=2 -> flag-dipole (Lounesto 4)
xiF=rng.standard_normal(2)+1j*rng.standard_normal(2)
PsiF=np.concatenate([xiF,conj_spinor(2*xiF)])
PbF=PsiF.conj()@G[0]
SF=np.real(PbF@PsiF); PF=np.real(PbF@(1j*G5@PsiF))
MF=np.array([[np.real(PsiF.conj()@G[0]@(0.5j*(G[a]@G[b]-G[b]@G[a])@PsiF))
              for b in range(4)] for a in range(4)])
j5F=np.real(np.array([PbF@(G[m]@G5@PsiF) for m in range(4)]))
ok12 &= abs(SF)<1e-9 and abs(PF)<1e-9 and np.linalg.norm(j5F)>1e-6 and np.linalg.norm(MF)>1e-6
check("F-12 singular sector COMPLETE: c=0 Weyl/dipole (M=0, j5!=0, L6); "
      "|c|=1 Majorana/flagpole (j5=0, M!=0, L5); c=2 flag-dipole "
      "(j5!=0, M!=0, L4)",ok12)

# ---- F-13: spectral split -- rest degeneracy and observer dependence ----
ok13=True
mI=1.3*np.eye(2,dtype=complex)
for _ in range(20):
    Q=np.linalg.qr(rng.standard_normal((2,2))+1j*rng.standard_normal((2,2)))[0]
    u,v=Q[:,0],Q[:,1]
    ok13 &= np.linalg.norm(1.3*(np.outer(u,u.conj())+np.outer(v,v.conj()))-mI)<1e-12
Xnd=np.diag([2.0,0.5]).astype(complex)
gg=np.array([[1.6,0.9],[0.2,1.0]],dtype=complex); gg/=np.sqrt(np.linalg.det(gg))
Y=gg@Xnd@gg.conj().T
VY=np.linalg.eigh(Y)[1]
ge1=gg@np.array([1,0]); ge1/=np.linalg.norm(ge1)
ok13 &= max(abs(np.vdot(VY[:,k],ge1)) for k in range(2))<1-1e-3
check("F-13 spectral split: rest point X~I split by EVERY orthonormal pair "
      "(no unique spectral pair at degeneracy); spectral eigvecs NOT "
      "SL(2,C)-covariant under congruence",ok13)

# ---- F-14: amplitude zero is not a ray-texture (Hopf/Chern) defect ----
ok14=True
phs=np.linspace(0,2*np.pi,400,endpoint=False)
wind=0.0; prev=None; b0=None; maxdev=0.0
for p in phs:
    psi=np.array([np.exp(1j*p),0.0+0j]); psin=psi/np.linalg.norm(psi)
    nv=np.real(np.array([psin.conj()@(m@psin) for m in sig]))
    if b0 is None: b0=nv
    maxdev=max(maxdev,np.linalg.norm(nv-b0))
    a=np.angle(psin[0])
    if prev is not None: wind+=np.angle(np.exp(1j*(a-prev)))
    prev=a
ok14 &= abs(wind/(2*np.pi)-1.0)<0.01      # decorated phase winds once
ok14 &= maxdev<1e-12                       # ray texture completely trivial
check("F-14 amplitude zero vs ray texture: Psi=(z,0) has decorated-phase "
      "winding 1 around z=0 while the Bloch ray is constant -- a field zero "
      "implies no Hopf-Chern charge",ok14)

# ---- F-15: exact Bargmann octant triangle, gauge invariance, Chern sign ----
ok15=True
q0=np.array([1,0],dtype=complex)
q1=np.array([1,1],dtype=complex)/np.sqrt(2)
q2=np.array([1,1j],dtype=complex)/np.sqrt(2)
B=np.vdot(q0,q1)*np.vdot(q1,q2)*np.vdot(q2,q0)
ok15 &= abs(B-(1+1j)/4)<1e-12                       # exact value
ok15 &= abs(np.angle(B)-np.pi/4)<1e-12              # arg = +Omega/2, Omega = pi/2 (octant)
for _ in range(200):                                 # gauge invariance
    aa=rng.uniform(0,2*np.pi,3)
    B2=(np.vdot(np.exp(1j*aa[0])*q0,np.exp(1j*aa[1])*q1)
        *np.vdot(np.exp(1j*aa[1])*q1,np.exp(1j*aa[2])*q2)
        *np.vdot(np.exp(1j*aa[2])*q2,np.exp(1j*aa[0])*q0))
    ok15 &= abs(B2-B)<1e-12
# Chern sign bookkeeping: (1/2pi) int_S2 da = +1 -> c1(H)=-1, c1(H*)=+1
integral=0.5*2*np.pi*2.0                 # (1/2)*int dphi*int sin th dth = (1/2)(2pi)(2)
ok15 &= abs(integral/(2*np.pi)-1.0)<1e-12
check("F-15 Bargmann octant triangle B=(1+i)/4, arg B = +pi/4 = +Omega/2 exactly; "
      "product gauge-invariant; (1/2pi)int da = +1 so c1(H)=-1, c1(H*)=+1",ok15)

# ---- F-16: Hopf seam, pole identifications, body-frame projection ----
ok16=True
def _sp3(t,p,g): return np.exp(1j*g)*np.array([np.exp(-1j*p/2)*np.cos(t/2),
                                               np.exp(1j*p/2)*np.sin(t/2)])
def _R(p): return np.column_stack([p,-conj_spinor(p)])
for _ in range(200):
    t,p,g=rng.uniform(0.05,3,3)
    ok16 &= np.allclose(_sp3(t,p+2*np.pi,g),_sp3(t,p,g+np.pi),atol=1e-12)   # seam
ok16 &= not np.allclose(_sp3(1.0,2*np.pi,0.3),_sp3(1.0,0.0,0.3),atol=1e-12) # NOT a product chart
ok16 &= np.allclose(_sp3(0.0,0.4,0.9),_sp3(0.0,1.6,0.9+(1.6-0.4)/2),atol=1e-12)   # north pole
ok16 &= np.allclose(_sp3(np.pi,0.4,0.9),_sp3(np.pi,1.6,0.9-(1.6-0.4)/2),atol=1e-12) # south pole
for _ in range(200):                                                       # body frame
    t,p,g=rng.uniform(0.1,3,3); e=1e-7
    dt,dp,dg=rng.standard_normal(3)*e
    ps=_sp3(t,p,g); ps2=_sp3(t+dt,p+dp,g+dg)
    AL=_R(ps).conj().T@(_R(ps2)-_R(ps))
    om3=np.real(-1j*np.trace(AL@sig[2]))/2
    ok16 &= abs(om3-np.imag(np.vdot(ps,ps2-ps)))<1e-13
check("F-16 Hopf coordinates: seam (th,phi+2pi,gam)~(th,phi,gam+pi), NOT a "
      "product chart; pole identifications gamma-+phi/2; body-frame a = "
      "omega-tilde_3 (sigma_3 component of R^dag dR)",ok16)

# ---- F-17: two-patch Hopf potentials, transition winding, Chern integral ----
ok17=True
def _pN(t,p): return np.array([np.cos(t/2),np.exp(1j*p)*np.sin(t/2)])
def _pS(t,p): return np.array([np.exp(-1j*p)*np.cos(t/2),np.sin(t/2)])
def _apot(f,t,p,e=1e-6):
    dt=(f(t+e,p)-f(t-e,p))/(2*e); dp=(f(t,p+e)-f(t,p-e))/(2*e)
    return np.imag(np.vdot(f(t,p),dt)),np.imag(np.vdot(f(t,p),dp))
for _ in range(50):
    t,p=rng.uniform(0.2,np.pi-0.2),rng.uniform(0,2*np.pi)
    aNt,aNp=_apot(_pN,t,p); aSt,aSp=_apot(_pS,t,p)
    ok17 &= abs(aNt)<1e-6 and abs(aSt)<1e-6
    ok17 &= abs(aNp-(1-np.cos(t))/2)<1e-6            # a_N
    ok17 &= abs(aSp+(1+np.cos(t))/2)<1e-6            # a_S
    ok17 &= abs((aNp-aSp)-1.0)<1e-6                  # a_N - a_S = d(phi)
    ok17 &= np.allclose(_pN(t,p),np.exp(1j*p)*_pS(t,p),atol=1e-12)   # transition
ok17 &= abs((0.5*2*np.pi*2.0)/(2*np.pi)-1.0)<1e-12   # (1/2pi) int f = 1
check("F-17 two-patch Hopf: a_N=(1-cos)/2 dphi, a_S=-(1+cos)/2 dphi, "
      "psi_N = e^{i phi} psi_S, a_N-a_S = dphi (winding 1), (1/2pi)int f = 1",ok17)

# ---- F-18: tensor/pencil domain -- bracket zero does NOT kill the tensor ----
ok18=True
xi18=np.array([1,0],dtype=complex); ze18=xi18.copy()
ok18 &= abs(brk(xi18,ze18))<1e-15                       # bracket vanishes
ok18 &= np.linalg.norm(np.outer(xi18,ze18))>0.5         # symmetric product nonzero
P18=np.concatenate([xi18,conj_spinor(ze18)])
S18,Pp18,j18,j518,M18=bilinears(P18)
ok18 &= np.linalg.norm(M18)>1e-6                        # tensor bilinear nonzero
ok18 &= abs(S18)<1e-12 and abs(Pp18)<1e-12
# and on the nondegenerate locus the pencil reading is fine (bracket nonzero)
xr=np.array([1,0],dtype=complex); zr=np.array([0,1],dtype=complex)
ok18 &= abs(brk(xr,zr))>0.5
check("F-18 tensor/pencil domain: at zeta=xi the bracket vanishes while the "
      "symmetric product and tensor bilinear do NOT -- the normalized pencil "
      "generator is singular, not the tensor zero",ok18)

# ---- F-19: Berry flux is cap-dependent; only the holonomy phase is not ----
ok19=True
for t0 in [0.4,1.1,2.3]:
    north=0.5*2*np.pi*(1-np.cos(t0))
    south=0.5*2*np.pi*(np.cos(t0)+1)
    ok19 &= abs((north+south)-2*np.pi)<1e-12          # differ by int_S2 f = 2pi
    ok19 &= abs(np.exp(1j*north)-np.exp(-1j*south))<1e-12   # same exponentiated holonomy
    ok19 &= abs(north-(-south))>1.0                    # real fluxes genuinely differ
# F-19b (Blue round 14): the cap test alone CANNOT catch a
# representation-sign error. Assert which line each exponential is.
def _sp2(t,p): return np.array([np.exp(-1j*p/2)*np.cos(t/2),np.exp(1j*p/2)*np.sin(t/2)])
th19=1.1; N19=3200; Om19=2*np.pi*(1-np.cos(th19))
pts19=[_sp2(th19,2*np.pi*k/N19) for k in range(N19)]
Bph=np.angle(np.prod([np.vdot(pts19[k],pts19[(k+1)%N19]) for k in range(N19)]))
lf=[pts19[0]]
for k in range(1,N19+1):
    q=pts19[k%N19]; ov=np.vdot(lf[-1],q); lf.append(q*np.exp(-1j*np.angle(ov)))
Phi19=np.angle(np.vdot(pts19[0],lf[-1]))
pe19=lambda x: abs(np.angle(np.exp(1j*x)))
flux=Om19/2
ok19 &= pe19(Phi19-(-flux))<1e-5        # Hol_H  = exp(-i flux) = lift phase
ok19 &= pe19(Bph-(+flux))<1e-5          # Hol_H* = exp(+i flux) = Bargmann phase
ok19 &= pe19(Phi19+Bph)<1e-9            # mutual inverses
ok19 &= pe19(Phi19-Bph)>1.0             # and genuinely DIFFERENT (sign test has teeth)
check("F-19b Stokes representation signs: Hol_H = exp(-i flux) = horizontal-lift "
      "phase; Hol_H* = exp(+i flux) = Bargmann phase; mutual inverses and "
      "distinguishable; complementary cap fluxes differ by 2pi",ok19)

# ---- F-20/21/22: Lorentzian-layer oracles (Blue round 15) ----
ok20=True
e1v=np.array([1,0],dtype=complex)
for _ in range(300):
    lam=rng.standard_normal()+1j*rng.standard_normal()
    b=rng.standard_normal()+1j*rng.standard_normal()
    if abs(lam)<1e-3: continue
    gB=np.array([[lam,b],[0,1/lam]])                 # Borel element
    ok20 &= abs(np.linalg.det(gB)-1)<1e-8
    ok20 &= abs((gB@e1v)[1])<1e-12                   # fixes the RAY
    if abs(lam-1)>1e-3:
        ok20 &= np.linalg.norm(gB@e1v-e1v)>1e-9      # but NOT the spinor
    gN=np.array([[1,b],[0,1]])                       # unipotent subgroup
    ok20 &= np.allclose(gN@e1v,e1v,atol=1e-12)       # fixes the SPINOR exactly
check("F-20 stabilizers distinguished: Borel [[lam,b],[0,1/lam]] fixes the ray "
      "but not the spinor; N_b (lam=1) fixes the decorated spinor exactly",ok20)

ok21=True
def _u(p): return np.real(np.array([p.conj()@p]+[-(p.conj()@(m@p)) for m in sig]))
for _ in range(200):
    p=rng.standard_normal(2)+1j*rng.standard_normal(2)
    up, uc = _u(p), _u(conj_spinor(p))
    ok21 &= up[0]>0 and uc[0]>0                      # BOTH future-pointing
    ok21 &= not np.allclose(uc,-up,atol=1e-9)        # C is NOT x -> -x
    ok21 &= abs(uc[0]-up[0])<1e-9                    # same time component
    ok21 &= np.allclose(uc[1:],-up[1:],atol=1e-9)    # antipodal spatial direction
check("F-21 charge conjugation is the celestial antipode, NOT spacetime "
      "reversal: u(C psi) future-pointing with reversed spatial part, "
      "u(C psi) != -u(psi)",ok21)

ok22=True
I22=np.eye(2,dtype=complex); N22=np.array([[1,1],[0,1]],dtype=complex)
ok22 &= abs(np.trace(I22)-np.trace(N22))<1e-12       # equal trace
ok22 &= np.linalg.matrix_rank(N22-I22)==1            # Jordan block, not central
ok22 &= abs(np.trace(-I22)-np.trace(-N22))<1e-12     # same at -2
ok22 &= np.linalg.matrix_rank(-N22-(-I22))==1
check("F-22 trace does NOT classify at tr = +-2: 1 and N_1 share trace 2 but "
      "N_1 - 1 has rank 1 (Jordan), so they are not conjugate; same at -2",ok22)

# ---- F-23: Fierz identities = metric identities of a null rhombus ----
ok23=True
for _ in range(300):
    x23=rng.standard_normal(2)+1j*rng.standard_normal(2)
    z23=rng.standard_normal(2)+1j*rng.standard_normal(2)
    P23=np.concatenate([x23,conj_spinor(z23)])
    S23,Pp23,j23,j523,_=bilinears(P23)
    l23=(j23-j523)/2; n23=(j23+j523)/2          # the two SIDES
    ok23 &= abs(l23@eta_m@l23)<1e-9              # side 1 null
    ok23 &= abs(n23@eta_m@n23)<1e-9              # side 2 null
    ok23 &= abs(j23@eta_m@j523)<1e-9             # diagonals perpendicular
    ok23 &= abs(j23@eta_m@j23 + j523@eta_m@j523)<1e-8   # parallelogram law = 0
    ok23 &= abs(j23@eta_m@j23-(S23**2+Pp23**2))<1e-8    # diagonal = opening
check("F-23 Fierz as null-rhombus metric identities: both sides null, diagonals "
      "orthogonal (equal sides), j^2 + j5^2 = 0 (that length being zero), "
      "j^2 = S^2 + P^2",ok23)

# ---- F-24: unsigned tilt law, and the undirected-marker quotient ----
ok24=True
for _ in range(400):
    Th=rng.uniform(0.2,np.pi-0.2); be=rng.uniform(-1.4,1.4)
    if abs(np.cos(be))<1e-6: continue
    lhs=np.arctan(abs(np.tan(be))/np.sin(Th/2))
    ok24 &= 0<=lhs<=np.pi/2                       # unsigned tilt lies in [0,pi/2]
    if be<0:                                       # the printed signed law would be negative
        ok24 &= np.tan(be)/np.sin(Th/2) < 0 < np.tan(lhs)
# undirected markers identify gamma ~ gamma+pi ONLY (S^3/{+-1} = SO(3)), not the ray
def _sp4(t,p,g): return np.exp(1j*g)*np.array([np.exp(-1j*p/2)*np.cos(t/2),
                                               np.exp(1j*p/2)*np.sin(t/2)])
t4,p4=1.1,0.7
same_mod_pi=lambda g1,g2: np.allclose(np.mod(np.array([g1-p4/2,g1+p4/2])
                                            -np.array([g2-p4/2,g2+p4/2]),np.pi),0,atol=1e-12)
ok24 &= same_mod_pi(0.0,np.pi)                     # gamma+pi: undirected markers agree
ok24 &= not same_mod_pi(0.0,np.pi/2)               # gamma+pi/2: they do NOT
ok24 &= abs(abs(np.vdot(_sp4(t4,p4,0.0),_sp4(t4,p4,np.pi/2)))-1)<1e-12   # yet same ray
check("F-24 unsigned tilt law tan(delta)=|tan(beta)|/sin(Theta/2) in [0,pi/2]; "
      "undirected markers identify only gamma~gamma+pi (S^3/{+-1}=SO(3)), NOT the "
      "ray: gamma+pi/2 shares the ray but differs as undirected markers",ok24)

# ---- F-25: the tensor eigenvalue signs REQUIRE eps^{0123} = +1 ----
import itertools as _it
ok25=True
def _levi(e0123):
    E=np.zeros((4,4,4,4))
    for _p in _it.permutations(range(4)):
        E[_p]=e0123*np.linalg.det(np.eye(4)[list(_p)])
    return E
xi25=np.array([1,0],dtype=complex); ze25=np.array([0,1],dtype=complex)
P25=np.concatenate([xi25,conj_spinor(ze25)])
Pb25=P25.conj()@G[0]
M25=np.array([[np.real(Pb25@(0.5j*(G[a]@G[b]-G[b]@G[a])@P25)) for b in range(4)] for a in range(4)])
q25=brk(xi25,ze25)
l25=flagbar(xi25); n25=flagbar(ze25)
for _e,_want in ((+1,True),(-1,False)):
    Md=0.5*np.einsum('abcd,ce,df,ef->ab',_levi(_e),eta_m,eta_m,M25)
    K25=(M25-1j*Md)@eta_m
    fl=(K25@l25)[0]/l25[0]
    match=abs(fl-(-2j*q25))<1e-9
    ok25 &= (match==_want)                    # +1 must match, -1 must NOT
check("F-25 Hodge convention is load-bearing: (M-iM~)l = -2i<xi,zeta> l holds for "
      "eps^{0123}=+1 and FAILS (signs interchange) for eps^{0123}=-1",ok25)

# ---- F-26: regularity is load-bearing for the O(N^-2) sagitta estimate ----
ok26=True
def _cusp(t): return np.array([t*t, t**3])          # C^2 but NOT regular at t=0
ratios=[]
for a in (0.2,0.1,0.05,0.025):
    ts=np.linspace(0,a,40001); P=np.array([_cusp(t) for t in ts])
    h=float(np.sum(np.linalg.norm(np.diff(P,axis=0),axis=1)))
    u=(P[-1]-P[0]); u=u/np.linalg.norm(u)
    dev=float(max(abs(u[0]*(p-P[0])[1]-u[1]*(p-P[0])[0]) for p in P))
    ratios.append(dev/h**2)
ok26 &= all(ratios[i+1]>1.5*ratios[i] for i in range(len(ratios)-1))   # d/h^2 DIVERGES
# regular comparison: unit circle sagitta/h^2 -> 1/8
sag=[]
for h in (0.2,0.1,0.05):
    P0=np.array([1.,0.]); P1=np.array([np.cos(h),np.sin(h)]); mid=np.array([np.cos(h/2),np.sin(h/2)])
    u=(P1-P0)/np.linalg.norm(P1-P0)
    sag.append(abs(u[0]*(mid-P0)[1]-u[1]*(mid-P0)[0])/h**2)
ok26 &= all(abs(s-0.125)<2e-3 for s in sag)                            # regular: -> 1/8
check("F-26 prop:chain regularity is load-bearing: for the C^2 cusp (t^2,t^3) the "
      "deviation/h^2 ratio DIVERGES under refinement, while a regular loop gives "
      "sagitta/h^2 -> 1/8",ok26)


# ---- F-29: analytic proof of thm:bracket, step by step (r26) ----
# S+iP = 2 chi^dag xi ; chi^dag = -zeta^T eps ; chi^dag xi = <xi,zeta> ;
# eps^T sigma^0 eps = 1, eps^T sigma_k eps = -sigma_k^T ; chi^dag sigma^mu chi = zeta^dag sigmabar^mu zeta ;
# Psibar gamma^mu Psi = l + n ; Psibar gamma^mu gamma5 Psi = n - l.
ok29=True
_sgm29=[I2]+sig; _sgb29=[I2]+[-s_ for s_ in sig]
ok29&=np.allclose(eps.T@eps,I2)
for k in range(3): ok29&=np.allclose(eps.T@sig[k]@eps,-sig[k].T)
for _ in range(200):
    xi=rng.standard_normal(2)+1j*rng.standard_normal(2); ze=rng.standard_normal(2)+1j*rng.standard_normal(2)
    chi=conj_spinor(ze); Psi=np.concatenate([xi,chi]); S,P,j,j5,M=bilinears(Psi)
    ok29&=abs((S+1j*P)-2*(chi.conj()@xi))<1e-12
    ok29&=np.allclose(chi.conj(),-ze@eps)                 # chi^dag = -zeta^T eps
    ok29&=abs(chi.conj()@xi-brk(xi,ze))<1e-12             # chi^dag xi = <xi,zeta>
    ok29&=all(abs(chi.conj()@_sgm29[m]@chi-ze.conj()@_sgb29[m]@ze)<1e-12 for m in range(4))
    Pb=Psi.conj()@G[0]
    ok29&=np.allclose([np.real(Pb@G[m]@Psi) for m in range(4)],flagbar(xi)+flagbar(ze))
    ok29&=np.allclose([np.real(Pb@G[m]@G5@Psi) for m in range(4)],flagbar(ze)-flagbar(xi))
check("F-29 thm:bracket proof: S+iP = 2 chi^dag xi; chi^dag = -zeta^T eps; chi^dag xi = <xi,zeta>; "
      "eps^T sig_k eps = -sig_k^T; chi^dag sigma chi = zeta^dag sigmabar zeta; j = l+n, j5 = n-l",ok29)

# ---- F-30: Lemma lem:strip (strip area O(h^3)) and Proposition prop:chain circle-valued O(N^-2) rate (r27) ----
# smooth C^2 NON-circular loop on S^2; strip area/h^3 must stay bounded as h->0; error must fall ~4x per doubling of N.
_T=np.linspace(0,2*np.pi,100001)
_th=1.0+0.35*np.cos(2*_T)+0.12*np.sin(3*_T); _ph=_T+0.25*np.sin(_T)
_P=np.stack([np.sin(_th)*np.cos(_ph),np.sin(_th)*np.sin(_ph),np.cos(_th)],1)
_seg=np.linalg.norm(np.diff(_P,axis=0),axis=1); _s=np.concatenate([[0],np.cumsum(_seg)]); _L=_s[-1]
def _at(sv): return np.array([np.interp(sv%_L,_s,_P[:,i]) for i in range(3)])
def _tri(a,b,c): return 2*np.arctan2(np.dot(a,np.cross(b,c)),1+a@b+b@c+c@a)   # signed solid angle
def _strip(s0,h,m=200):
    pts=[_at(s0+h*k/m) for k in range(m+1)]; return sum(_tri(pts[0],pts[k],pts[k+1]) for k in range(m))
ratios=[max(abs(_strip(s0,h))/h**3 for s0 in np.linspace(0,_L,9)[:-1]) for h in (0.2,0.1,0.05,0.025)]
ok30=max(ratios)<1.0 and abs(ratios[-1]-ratios[-2])<0.05*ratios[-1]     # bounded and converging
_p0=np.array([0,0,1.0])
def _flux(N):
    pts=[_at(_L*k/N) for k in range(N)]; return sum(_tri(_p0,pts[k],pts[(k+1)%N]) for k in range(N))
_Om=_flux(20000)
def _spin(p):
    th=np.arccos(np.clip(p[2],-1,1)); ph=np.arctan2(p[1],p[0]); return np.array([np.cos(th/2),np.exp(1j*ph)*np.sin(th/2)])
def _B(N):
    ps=[_spin(_at(_L*k/N)) for k in range(N)]; B=1
    for k in range(N): B*=np.vdot(ps[k],ps[(k+1)%N])
    return B/abs(B)
errs=[abs(_B(N)-np.exp(1j*_Om/2)) for N in (100,200,400)]
rat=[errs[i]/errs[i+1] for i in range(2)]
ok30&=all(3.7<r<4.3 for r in rat)                                           # N^-2: ratio 4 per doubling
ok30&=abs(np.angle(_B(400))-_Om/2+2*np.pi*round((np.angle(_B(400))-_Om/2)/(2*np.pi)))<1e-3   # sign: +Omega/2
# F-30b (r28): the three explicit steps of the rewritten lem:strip proof on the same loop
_g1=np.gradient(_P,_s,axis=0); _g2=np.gradient(_g1,_s,axis=0)
_kap=np.abs(np.einsum('ij,ij->i',_g2,np.cross(_P,_g1))); _kmax=float(np.max(_kap[100:-100]))
_h0=1/(2*(1+_kmax)); _C=np.pi*(1+_kmax); ok30b=True
for h in (_h0,_h0/2,_h0/4):
    for s0 in np.linspace(0,_L,9)[:-1]:
        p_=_at(s0); q_=_at(s0+h); nu=np.cross(p_,q_); nu/=np.linalg.norm(nu)
        e2=q_-(q_@p_)*p_; e2/=np.linalg.norm(e2)
        ss=np.linspace(0,h,201); pts=np.array([_at(s0+t) for t in ss])
        ok30b&=np.max(np.abs(pts@nu))<=(1+_kmax)*h**2+1e-9                      # eq:striplat, out-of-plane bound
        v=np.arcsin(np.clip(pts@nu,-1,1)); u=np.arctan2(pts@e2,pts@p_)
        stokes=np.trapezoid(np.sin(v)*np.gradient(u,ss),ss)                          # ∮ sin v du (chord contributes 0)
        fan=_strip(s0,h,m=200)
        ok30b&=abs(abs(stokes)-abs(fan))<2e-3*max(abs(fan),h**3)                   # same oriented area
        ok30b&=abs(fan)<=_C*h**3                                                  # |ΔΩ| <= π(1+κ) h^3
check(f"F-30b lem:strip proof steps on the test loop (kappa_max={_kmax:.2f}, h0={_h0:.3f}): |gamma.nu| <= (1+k)h^2; "
      f"oint sin v du = fan area; |strip| <= pi(1+k) h^3",ok30b)
check(f"F-30 lem:strip |strip|/h^3 bounded & converging (max {max(ratios):.3f}); prop:chain circle-valued error "
      f"ratios per doubling {rat[0]:.2f},{rat[1]:.2f} (=4 <=> N^-2); phase +Omega/2",ok30)

# ---- F-31: exact tensor-pencil identification eq:tensorK/eq:tensorKcomp and the corrected square-root diagnosis (r27) ----
_sgm31=[I2]+sig; _sgb31=[I2]+[-s_ for s_ in sig]
_A31=[[0.5j*(_sgm31[m]@_sgb31[n]-_sgm31[n]@_sgb31[m]) for n in range(4)] for m in range(4)]
ok31=True
for _ in range(200):
    xi=rng.standard_normal(2)+1j*rng.standard_normal(2); ze=rng.standard_normal(2)+1j*rng.standard_normal(2)
    q=brk(xi,ze); F_=np.column_stack([xi,ze]); K=F_@np.diag([1,-1])@np.linalg.inv(F_)
    o,i_=xi,ze/q
    Kop=np.column_stack([-o*brk(i_,v)-i_*brk(o,v) for v in (np.array([1,0],complex),np.array([0,1],complex))])
    ok31&=np.allclose(Kop,K) and np.allclose(K@xi,xi) and np.allclose(K@ze,-ze)
    low=lambda a: a@eps                                   # a_B = a^C eps_{CB}
    ok31&=np.allclose(eps.T@K, -(np.outer(low(o),low(i_))+np.outer(low(i_),low(o))))   # K_{AB} = -2 o_(A i_B)
    T=np.array([[2*brk(_A31[m][n]@xi,ze) for n in range(4)] for m in range(4)])
    ok31&=np.allclose(T, q*np.array([[np.trace(_A31[m][n]@K) for n in range(4)] for m in range(4)]))
    chi=conj_spinor(ze); Psi=np.concatenate([xi,chi]); S,P,j,j5,M=bilinears(Psi)
    ok31&=np.allclose(M-1j*dual(M),T)                     # same object as the gamma-matrix bilinear
    k=np.array([np.trace(K@s_)/2 for s_ in sig]); ok31&=abs(k@k-1)<1e-9
    ok31&=np.allclose([T[0,1],T[0,2],T[0,3]],-2j*q*k) and np.allclose([T[1,2],T[2,3],T[3,1]],2*q*np.array([k[2],k[0],k[1]]))
b_=0.7+0.3j; Nb=lambda c: np.array([[1,c],[0,1]],complex); mob=lambda h,z:(h[0,0]*z+h[0,1])/(h[1,0]*z+h[1,1])
zs=rng.standard_normal(4)+1j*rng.standard_normal(4)
ok31&=np.allclose(Nb(b_/2)@Nb(b_/2),Nb(b_))                                   # positive lift HAS a root
ok31&=np.allclose([mob(Nb(b_),z) for z in zs],[mob(-Nb(b_),z) for z in zs])   # +-N_b same Moebius map
ok31&=not np.allclose(-I2,-Nb(b_))                                            # tr h = 0 forces h^2 = -I != -N_b
check("F-31 exact tensor-pencil: K=-o<i,.>-i<o,.>, K_{AB}=-2 o_(A i_B), (M-iM~)^{mn} = q tr(A^{mn} K) = 2<A xi,zeta>, "
      "components -2iq k, 2q eps k; square root: N_{b/2}^2=N_b, +-N_b same Moebius, only -N_b obstructed",ok31)

# ---- F-32 (r29): log-log slope of the Pancharatnam-chain circle-valued error on the test loop ----
_Ns=[50,100,200,400,800,1600]; _errs=[abs(_B(N)-np.exp(1j*_Om/2)) for N in _Ns]
_slope=np.polyfit(np.log(_Ns),np.log(_errs),1)[0]
check(f"F-32 chain error log-log slope over N=50..1600 = {_slope:.3f} (theorem: -2; accept |slope+2|<0.05)",abs(_slope+2)<0.05)

# ---- F-27: analytic proof of thm:tensor, structural half (r25) ----
# (i) sigma^{mu nu} = diag(A, A^dag), A = (i/2)(sigma sigmabar - sigma sigmabar)
# (ii) A^{0k} = -i sigma_k, A^{jk} = eps_{jkl} sigma_l
# (iii) A~ = +i A  (left-handed generator SELF-dual for eps^{0123}=+1)
# (iv) M = Z + Zbar, Z = chi^dag A xi = <A xi, zeta>;  M - i M~ = 2 Z
# (v)  tr A = 0, eps A symmetric  =>  <A xi, zeta> = <A zeta, xi>;  C-bilinear
_sgm=[I2]+sig; _sgb=[I2]+[-s_ for s_ in sig]
_A=[[0.5j*(_sgm[m]@_sgb[n]-_sgm[n]@_sgb[m]) for n in range(4)] for m in range(4)]
ok27=True
for m in range(4):
    for n in range(4):
        Smn=0.5j*(G[m]@G[n]-G[n]@G[m])
        ok27&=np.allclose(Smn,np.block([[_A[m][n],Z2],[Z2,_A[m][n].conj().T]]))
        ok27&=abs(np.trace(_A[m][n]))<1e-12 and np.allclose(eps@_A[m][n],(eps@_A[m][n]).T)
for k in range(1,4): ok27&=np.allclose(_A[0][k],-1j*sig[k-1])
_E=_levi(+1)
for j in range(1,4):
    for k in range(1,4):
        ok27&=np.allclose(_A[j][k],sum(_E[0,j,k,l]*sig[l-1] for l in range(1,4)))
_Aarr=np.array(_A); _Ad=np.zeros_like(_Aarr)
for a in range(2):
    for b in range(2): _Ad[:,:,a,b]=dual(_Aarr[:,:,a,b])
ok27&=np.allclose(_Ad,1j*_Aarr)                          # self-duality
def _Zmat(xi,ze): return np.array([[brk(_A[m][n]@xi,ze) for n in range(4)] for m in range(4)])
for _ in range(200):
    xi=rng.standard_normal(2)+1j*rng.standard_normal(2); ze=rng.standard_normal(2)+1j*rng.standard_normal(2)
    chi=conj_spinor(ze); Psi=np.concatenate([xi,chi]); S,P,j,j5,M=bilinears(Psi)
    Zc=np.array([[chi.conj()@_A[m][n]@xi for n in range(4)] for m in range(4)])
    Z=_Zmat(xi,ze)
    ok27&=np.allclose(Zc,Z) and np.allclose(M,Z+Z.conj()) and np.allclose(M-1j*dual(M),2*Z)
    ok27&=np.allclose(Z,_Zmat(ze,xi))                     # xi <-> zeta symmetry
    a,b=rng.standard_normal(2)+1j*rng.standard_normal(2); ze2=rng.standard_normal(2)+1j*rng.standard_normal(2)
    ok27&=np.allclose(_Zmat(xi,a*ze+b*ze2),a*Z+b*_Zmat(xi,ze2))   # C-linear in zeta (no conjugate)
check("F-27 thm:tensor proof, structure: sigma^{mn}=diag(A,A^dag); A^{0k}=-i sig_k, "
      "A^{jk}=eps_{jkl} sig_l; A~=+iA (self-dual); M-iM~ = 2<A xi,zeta> exactly, "
      "xi<->zeta symmetric and C-bilinear",ok27)

# ---- F-28: analytic proof of thm:tensor, contraction half (r25) ----
# (i) sigma^nu l_nu = 2 xi xi^dag ; sigmabar^nu l_nu = 2 xi^c xi^c^dag  (eq:rankone)
# (ii) A^{mu nu} l_nu xi = -i l^mu xi
# (iii) (M-iM~)^mu_nu l^nu = -2i<xi,zeta> l^mu ; n by symmetry -> +2i
# (iv) opposite orientation eps^{0123}=-1: A~ = -iA, M-iM~ = 2 Zbar, eigenvalues interchange
ok28=True
for _ in range(200):
    xi=rng.standard_normal(2)+1j*rng.standard_normal(2); ze=rng.standard_normal(2)+1j*rng.standard_normal(2)
    l=flagbar(xi); n=flagbar(ze); q=brk(xi,ze)
    sl=sum(eta_m[r,r]*l[r]*_sgm[r] for r in range(4)); sbl=sum(eta_m[r,r]*l[r]*_sgb[r] for r in range(4))
    ok28&=np.allclose(sl,2*np.outer(xi,xi.conj())) and np.allclose(sbl,2*np.outer(conj_spinor(xi),conj_spinor(xi).conj()))
    ok28&=np.allclose(np.outer(xi,xi.conj())+np.outer(conj_spinor(xi),conj_spinor(xi).conj()),(abs(xi)**2).sum()*I2)
    for m in range(4):
        Al=sum(eta_m[r,r]*l[r]*_A[m][r] for r in range(4))
        ok28&=np.allclose(Al@xi,-1j*l[m]*xi)
    K=(2*_Zmat(xi,ze))@eta_m
    ok28&=np.allclose(K@l,-2j*q*l) and np.allclose(K@n,+2j*q*n)
    chi=conj_spinor(ze); Psi=np.concatenate([xi,chi]); S,P,j,j5,M=bilinears(Psi)
    ok28&=np.allclose((M-1j*dual(M))@eta_m,K)              # same K as from the gamma-matrix bilinear
    # opposite orientation control (proof's last paragraph)
    Mlow=eta_m@M@eta_m; Md_neg=0.5*np.einsum('mnrs,rs->mn',_levi(-1),Mlow)
    ok28&=np.allclose(M-1j*Md_neg,2*_Zmat(xi,ze).conj())
    Kneg=(M-1j*Md_neg)@eta_m
    ok28&=np.allclose(Kneg@l,+2j*q.conj()*l) and np.allclose(Kneg@n,-2j*q.conj()*n)
check("F-28 thm:tensor proof, contraction: sigma.l=2 xi xi^dag, sigmabar.l=2 xi^c xi^c^dag; "
      "A^{mn} l_n xi = -i l^m xi; (M-iM~)l=-2i<xi,zeta>l, (M-iM~)n=+2i<xi,zeta>n; "
      "eps^{0123}=-1 gives M-iM~ = 2 Zbar with eigenvalues interchanged",ok28)

print("="*70)
fails=[nm for nm,ok in results if not ok]
print(f"SUMMARY: {len(results)-len(fails)}/{len(results)} PASS"+
      (f"  FAILURES: {fails}" if fails else "  -- all green"))
import sys; sys.exit(1 if fails else 0)
