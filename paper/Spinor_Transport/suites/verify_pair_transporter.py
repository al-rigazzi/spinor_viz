"""Checks for the subsection "Two spins: the pair state as a transporter".

Each state is a random 2x2 matrix c of amplitudes, first spin = row. The
quantum side of every check (probabilities, reduced states, concurrence) is
computed from the 4-component state vector and the Pauli matrices alone, not
from the matrix G of the paper. Controls confirm that wrong versions fail.
numpy only; fixed seed."""
import sys
import numpy as np

rng = np.random.default_rng(20261231)
SG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
ONE, EPS = np.eye(2), np.array([[0, 1], [-1, 0]], dtype=complex)   # EPS = i sigma_2
N, TOL = 2000, 1e-9
worst, results = {}, []

def note(key, err): worst[key] = max(worst.get(key, 0.0), float(np.max(np.abs(err))))
def check(name, ok): results.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}")
def dot(v): return np.tensordot(v, SG, axes=1)
def bloch(x): return np.array([np.vdot(x, m @ x).real for m in SG])
def unit(k): v = rng.normal(size=k) + 1j*rng.normal(size=k); return v/np.linalg.norm(v)
def direction(): v = rng.normal(size=3); return v/np.linalg.norm(v)
def lorentz(g):
    """4x4 matrix of X -> g X g^dagger on X = x0 + x.sigma."""
    basis = [ONE, *SG]
    return np.array([[np.trace(m @ g @ n @ g.conj().T).real/2 for n in basis] for m in basis])

def analyse(c):
    """Everything the proposition derives from G, for one state."""
    G = np.sqrt(2)*c.T @ EPS
    d = np.linalg.det(G); g = G/np.sqrt(d + 0j)
    left, sv, right = np.linalg.svd(g)
    U = left @ right; B = left @ np.diag(sv) @ left.conj().T            # g = B U
    U, B = U/np.sqrt(np.linalg.det(U)), B
    if np.linalg.norm(B @ U - g) > np.linalg.norm(B @ U + g): U = -U
    omega = np.log(sv[0]/sv[1])
    axis = np.array([np.trace(m @ B).real/2 for m in SG])
    axis = axis/np.linalg.norm(axis) if np.linalg.norm(axis) > 1e-12 else axis
    return G, abs(d), g, U, B, omega, axis

for _ in range(N):
    c = unit(4).reshape(2, 2); vec = c.reshape(4)
    G, C, g, U, B, om, n = analyse(c)

    # singlet and triplet amplitudes against explicit basis states
    singlet = np.array([0, 1, -1, 0])/np.sqrt(2)
    kap, tau = np.trace(G)/2, np.array([np.trace(m @ G)/2 for m in SG])
    note("singlet", kap - singlet @ vec)
    note("norm", abs(kap)**2 + np.sum(np.abs(tau)**2) - 1)

    # concurrence from the spin-flipped state
    flip = np.kron(SG[1], SG[1]) @ vec.conj()
    wootters = abs(np.vdot(vec, flip))
    note("concurrence", [C - wootters, abs(kap**2 - tau @ tau) - wootters])

    # reduced state of the second spin, from the state vector
    rho = np.einsum('jk,jl->kl', c, c.conj())
    r = np.array([np.trace(m @ rho).real for m in SG]); rl = np.linalg.norm(r)
    note("polar", [np.linalg.norm(B @ U - g), abs(np.linalg.det(U) - 1),
                   np.linalg.norm(U @ U.conj().T - ONE),
                   np.linalg.norm(B - np.cosh(om/2)*ONE - np.sinh(om/2)*dot(n))])
    note("rapidity", [C*np.cosh(om) - 1, np.linalg.norm(np.tanh(om)*n - r)])
    note("control", 0); worst["control"] = min(worst["control"] or 9, abs(C - 1/np.cosh(om/2)))

    # first spin found along xi: contract the state vector with xi
    xi = unit(2); a = bloch(xi)
    zeta = np.einsum('j,jk->k', xi.conj(), c)
    p = np.vdot(zeta, zeta).real; pb = bloch(zeta)
    note("collapse", zeta + G @ EPS @ xi.conj()/np.sqrt(2))
    note("fourvec", np.array([p, *pb]) - C/2*lorentz(g) @ np.array([1, *-a]))
    R = lorentz(U)[1:, 1:]; ap = -R @ a
    note("chance", p - (1 + r @ ap)/2)
    note("aberration", (pb @ n)/p - (ap @ n + rl)/(1 + rl*(ap @ n)))

    # both outcomes, drawn with their chances as lengths
    zeta2 = np.einsum('j,jk->k', (EPS @ xi.conj()).conj(), c); pb2 = bloch(zeta2)
    note("triangle", [np.linalg.norm(pb + pb2 - r), np.linalg.norm(pb) + np.linalg.norm(pb2) - 1])
    note("foci", np.linalg.norm(pb) + np.linalg.norm(pb - r) - 1)
    rel = pb - r/2; along = rel @ n; across = np.linalg.norm(rel - along*n)
    note("axes", (2*along)**2 + (2*across/C)**2 - 1)
    Q = np.column_stack([zeta, zeta2])
    note("remark", abs(np.linalg.det(Q)) - C/2)

    # maximally entangled: the transporter theorem
    h = unit(2); M = np.column_stack([h, EPS @ h.conj()]); M = M/np.sqrt(np.linalg.det(M))
    cm = (EPS @ (M/np.sqrt(2)).T); Gm = np.sqrt(2)*cm.T @ EPS          # any state with G in SU(2)
    note("inverse", Gm - M)
    zm = -np.sqrt(2)*np.einsum('j,jk->k', xi.conj(), cm); xc = EPS @ xi.conj()
    s, V = np.vdot(xc, zm), np.array([np.vdot(xc, m @ zm) for m in SG])
    note("theorem1", s.real*ONE + 1j*dot(V.imag) - Gm)
    km, tm = np.trace(Gm)/2, np.array([np.trace(m @ Gm)/2 for m in SG])
    note("theorem1", [km.imag, *tm.real])

    # operations on the two spins act at the two ends of g
    h0, h1 = ([np.column_stack([v, EPS @ v.conj()]) for v in (unit(2), unit(2))])
    h0, h1 = h0/np.sqrt(np.linalg.det(h0)), h1/np.sqrt(np.linalg.det(h1))
    moved = (np.kron(h0, h1) @ vec).reshape(2, 2)
    note("ends", np.sqrt(2)*moved.T @ EPS - h1 @ G @ np.linalg.inv(h0))

    # correlation of the singlet, and of opposite arrows fixed in advance
    x, y = direction(), direction()
    note("singletcorr", np.vdot(singlet, np.kron(dot(x), dot(y)) @ singlet).real + x @ y)

labels = {
    "singlet": "P-1 kappa = tr G/2 is the singlet amplitude",
    "norm": "P-1 |kappa|^2 + |tau|^2 = 1",
    "collapse": "P-1 first spin found along xi leaves -G xi^c/sqrt(2)",
    "concurrence": "P-2 |det G| = |kappa^2 - tau.tau| = concurrence from the spin flip",
    "polar": "P-3 g = exp(omega n.sigma/2) U with U in SU(2)",
    "rapidity": "P-3 concurrence = 1/cosh(omega), Bloch vector r = tanh(omega) n",
    "fourvec": "P-4 (p, p b') = (C/2) Lambda(g) (1, -a)",
    "chance": "P-4 p = (1 + r.a')/2 with a' = -R(U) a",
    "aberration": "P-4 b' is a' aberrated by the boost of velocity r",
    "triangle": "P-5 the two outcomes: arrows add to r, lengths add to 1",
    "foci": "P-5 end points on the ellipsoid with foci 0 and r, long axis 1",
    "axes": "P-5 its short axis is the concurrence",
    "remark": "P-5 |q| = C/2 in the remark on unequal lengths",
    "inverse": "P-6 every SU(2) element is the matrix of a state",
    "theorem1": "P-6 maximal entanglement: g is the transporter xi^c -> second spin, kappa real, tau imaginary",
    "ends": "P-6 operations h0, h1 on the two spins: g -> h1 g h0^-1",
    "singletcorr": "P-7 singlet correlation is -a.b",
}
for key, name in labels.items(): check(f"{name}  (max error {worst[key]:.1e}, {N} states)", worst[key] < TOL)
check(f"P-3 control: 1/cosh(omega/2) is rejected  (closest approach {worst['control']:.1e})", worst["control"] > 1e-6)

# Opposite arrows +-m fixed in advance, each measured with its own Born rule.
# The mean of m_j m_k over directions is exact on the six points +-e_k.
pts = np.vstack([np.eye(3), -np.eye(3)])
mix = sum(np.kron((ONE + dot(m))/2, (ONE - dot(m))/2) for m in pts)/6
err = max(abs(np.trace(mix @ np.kron(dot(x), dot(y))).real + x @ y/3)
          for x, y in ((direction(), direction()) for _ in range(200)))
check(f"P-7 opposite arrows fixed in advance: correlation -a.b/3  (max error {err:.1e})", err < TOL)
flip = np.kron(SG[1], SG[1]); lam = np.sort(np.sqrt(np.abs(np.linalg.eigvals(mix @ flip @ mix.conj() @ flip))))[::-1]
check(f"P-7 and the concurrence of that mixture is 0  (Wootters value {lam[0]-lam[1:].sum():.1e})", lam[0]-lam[1:].sum() < TOL)
sample = rng.normal(size=(400000, 3)); sample /= np.linalg.norm(sample, axis=1)[:, None]
second = sample.T @ sample/len(sample)
check(f"P-7 the six points stand for the uniform sphere: <m m^T> = 1/3  (sampled, error {np.abs(second-np.eye(3)/3).max():.1e})",
      np.abs(second - np.eye(3)/3).max() < 5e-3)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
