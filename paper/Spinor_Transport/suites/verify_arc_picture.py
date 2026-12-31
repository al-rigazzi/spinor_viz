"""Checks for the arc picture of the transporter (Section "Arcs, twists, and
the two directions") and of the
remark on the rhombus for unequal lengths.

Part A is symbolic: polynomials with exact rational coefficients, reduced by
i^2 = -1 and sin^2 = 1 - cos^2, so a PASS is an identity and not a sample.
Part B checks the statements about paths and frames on random spinors.
Standard library and numpy only."""
import sys
from fractions import Fraction
import numpy as np

results = []
def check(name, ok):
    results.append((name, bool(ok))); print(f"[{'PASS' if ok else 'FAIL'}] {name}")

# ---------------------------------------------------------------- exact ring
VARS = ["i"] + [f"{z}{k}" for z in "xy" for k in range(1, 5)] + [
    f"{f}{k}" for k in "hbuv" for f in "cs"]   # cos/sin of the four angles
IDX = {v: k for k, v in enumerate(VARS)}

class P:
    def __init__(self, terms=None): self.t = {k: c for k, c in (terms or {}).items() if c}
    @staticmethod
    def of(x): return x if isinstance(x, P) else P({(0,)*len(VARS): Fraction(x)})
    def __add__(self, o):
        t = dict(self.t)
        for k, c in P.of(o).t.items(): t[k] = t.get(k, 0) + c
        return P(t)
    __radd__ = __add__
    def __neg__(self): return P({k: -c for k, c in self.t.items()})
    def __sub__(self, o): return self + (-P.of(o))
    def __rsub__(self, o): return P.of(o) - self
    def __mul__(self, o):
        t = {}
        for k, c in self.t.items():
            for l, d in P.of(o).t.items():
                m = tuple(a + b for a, b in zip(k, l)); t[m] = t.get(m, 0) + c*d
        return P(t).reduce()
    __rmul__ = __mul__
    def reduce(self):
        out, todo = {}, list(self.t.items())
        while todo:
            k, c = todo.pop()
            for v in [IDX["i"]] + [IDX["s"+a] for a in "hbuv"]:
                if k[v] >= 2:
                    low = k[:v] + (k[v]-2,) + k[v+1:]
                    if v == 0: todo.append((low, -c))
                    else:
                        cos = list(low); cos[v-1] += 2
                        todo += [(low, c), (tuple(cos), -c)]
                    break
            else: out[k] = out.get(k, 0) + c
        return P(out)
    def conj(self): return P({k: -c if k[0] % 2 else c for k, c in self.t.items()})
    def re(self): return (self + self.conj())*Fraction(1, 2)
    def im(self): return (self - self.conj())*Fraction(1, 2)*(-I)
    def zero(self): return not self.reduce().t

def var(n): return P({tuple(int(k == IDX[n]) for k in range(len(VARS))): Fraction(1)})
I, half = var("i"), Fraction(1, 2)
eq = lambda A, B: all((P.of(x)-P.of(y)).zero() for x, y in zip(A, B))
SIG = [[[0, 1], [1, 0]], [[0, -I], [I, 0]], [[1, 0], [0, -1]]]
mul = lambda A, B: [[sum((P.of(A[r][k])*B[k][c] for k in (0, 1)), P()) for c in (0, 1)] for r in (0, 1)]
app = lambda A, x: [sum((P.of(A[r][k])*x[k] for k in (0, 1)), P()) for r in (0, 1)]
ip = lambda x, y: x[0].conj()*y[0] + x[1].conj()*y[1]
vec = lambda x, y: [ip(x, app(S, y)) for S in SIG]
dot = lambda u, v: sum((P.of(a)*b for a, b in zip(u, v)), P())
cross = lambda u, v: [P.of(u[1])*v[2]-P.of(u[2])*v[1], P.of(u[2])*v[0]-P.of(u[0])*v[2], P.of(u[0])*v[1]-P.of(u[1])*v[0]]
scale = lambda k, u: [P.of(k)*x for x in u]
add = lambda *us: [sum((P.of(x) for x in xs), P()) for xs in zip(*us)]
def quat(c0, c):      # c0 + i c.sigma
    return [[P.of(c0)*int(r == k) + I*sum((P.of(c[j])*SIG[j][r][k] for j in range(3)), P()) for k in (0, 1)] for r in (0, 1)]
flat = lambda A: [x for r in A for x in r]

print("A. Symbolic identities"); print("-"*70)
x, y = ([var(f"{z}1")+I*var(f"{z}2"), var(f"{z}3")+I*var(f"{z}4")] for z in "xy")
s, V, a, b, Nx, Ny = ip(x, y), vec(x, y), vec(x, x), vec(y, y), ip(x, x), ip(y, y)
combo = lambda sign: add(scale(half*Ny, a), scale(half*Nx, b), scale(sign*half*I, cross(a, b)))
check("A-1 conj(s) V = (a + b - i a x b)/2, all spinors", eq(scale(s.conj(), V), combo(-1)))
check("A-1 control: the opposite sign of a x b is rejected", not eq(scale(s.conj(), V), combo(+1)))
check("A-2 |s|^2 = (1 + a.b)/2, all spinors", eq([s.conj()*s], [half*(Nx*Ny + dot(a, b))]))
p = x[0].conj()*y[0] + x[1]*y[1].conj(); q = x[0].conj()*y[1] - x[1]*y[0].conj()
g = [[p, -q.conj()], [q, p.conj()]]
check("A-3 g = [[p,-q*],[q,p*]] = Re s + i Im V.sigma", eq(flat(g), flat(quat(s.re(), [v.im() for v in V]))))
check("A-3 g phi = psi", eq(app(g, x), scale(Nx, y)))

Q = [[x[0], y[0]], [x[1], y[1]]]; Qd = [[x[0].conj(), x[1].conj()], [y[0].conj(), y[1].conj()]]
q2 = x[0]*y[1] - x[1]*y[0]; ab = add(a, b); n4 = Nx + Ny
herm = [[half*(n4*int(r == k) + sum((P.of(ab[j])*SIG[j][r][k] for j in range(3)), P())) for k in (0, 1)] for r in (0, 1)]
check("A-9 Q Q^+ = [(|a|+|b|) 1 + (a+b).sigma]/2, any norms", eq(flat(mul(Q, Qd)), flat(herm)))
check("A-9 |a+b|^2 = (|a|+|b|)^2 - 4|q|^2, any norms", eq([dot(ab, ab)], [n4*n4 - 4*(q2.conj()*q2)]))
check("A-9 Re(conj(s) V) = (|b| a + |a| b)/2, any norms", eq([z.re() for z in scale(s.conj(), V)], add(scale(half*Ny, a), scale(half*Nx, b))))
check("A-10 a.V = |a| s, any norms: s = cos(Theta/2) - i sin(Theta/2) n.a", eq([dot(a, V)], [Nx*s]))

# Normal form: m = x, d = y, n0 = z; h = Theta_ab/4, b = beta, u, v = half twists
ch, sh, cb, sb = var("ch"), var("sh"), var("cb"), var("sb")
C, S, e = ch*ch-sh*sh, 2*ch*sh, cb+I*sb           # cos, sin of Theta_ab/2; e^{i beta}
m, d, n0 = [1, 0, 0], [0, 1, 0], [0, 0, 1]
phi, psi0 = [ch+I*sh, ch-I*sh], [ch-I*sh, ch+I*sh]   # each times 1/sqrt(2)
psi = scale(e, psi0); H = lambda z: half*z
s, V = H(ip(phi, psi)), scale(half, vec(phi, psi)); a, b = scale(half, vec(phi, phi)), scale(half, vec(psi, psi))
check("A-4 a, b = cos m -+ sin d", eq(a, add(scale(C, m), scale(-S, d))) and eq(b, add(scale(C, m), scale(S, d))))
form = lambda e, n: scale(e, add(m, scale(-I*S, n)))
check("A-4 s = e^{i beta} cos,  V = e^{i beta}(m - i sin n0)", eq([s], [e*C]) and eq(V, form(e, n0)))
c = [v.im() for v in V]; R = [v.re() for v in V]
check("A-5 Re V, Im V in the basis (m, n0)", eq(R, add(scale(cb, m), scale(sb*S, n0))) and eq(c, add(scale(sb, m), scale(-S*cb, n0))))
check("A-5 both lie on the ellipse with semi-axes 1, sin", all(eq([S*S*w[0]*w[0]+w[2]*w[2]], [S*S]) for w in (R, c)))
ta, tb = cross(n0, a), cross(n0, b)
check("A-6 departure: -c x a = sin (cos beta t_a + sin beta n0)", eq(scale(-1, cross(c, a)), scale(S, add(scale(cb, ta), scale(sb, n0)))))
check("A-6 arrival:   -c x b = sin (cos beta t_b - sin beta n0)", eq(scale(-1, cross(c, b)), scale(S, add(scale(cb, tb), scale(-sb, n0)))))
G = quat(s.re(), c)
check("A-6 g phi = psi in the normal form", eq(app(G, phi), psi))
cu, su, cv, sv = (var(n) for n in ("cu", "su", "cv", "sv"))
twist = lambda C_, S_, n: quat(C_, scale(-S_, n))  # exp(-i chi n.sigma/2)
ea, eb = cu-I*su, cv-I*sv
f2, p2 = scale(ea, phi), scale(eb, psi)
check("A-7 a frame twist chi multiplies its spinor by e^{-i chi/2}", eq(app(twist(cu, su, a), phi), f2) and eq(app(twist(cv, sv, b), psi), p2))
G2 = quat(H(ip(f2, p2)).re(), [(half*v).im() for v in vec(f2, p2)])
check("A-7 g -> T_b(chi_b) g T_a(chi_a)^{-1}", eq(flat(G2), flat(mul(mul(twist(cv, sv, b), G), twist(cu, -su, a)))))
check("A-7 g T_a(chi) = T_b(chi) g: equal twists cancel", eq(flat(mul(G, twist(cu, su, a))), flat(mul(twist(cu, su, b), G))))
rel = (cu+I*su)*(cv-I*sv)
check("A-7 (s, V) -> e^{-i(chi_b-chi_a)/2} (s, V)", eq([H(ip(f2, p2))]+scale(half, vec(f2, p2)), scale(rel, [s]+V)))
mp = scale(-1, psi)
check("A-8 psi -> -psi: (s, V) -> -(s, V)", eq([H(ip(phi, mp))]+scale(half, vec(phi, mp)), scale(-1, [s]+V)))
sr, Vr = H(ip(psi, phi)), scale(half, vec(psi, phi))
check("A-8 b -> a: (s, V) -> conj(s, V), same form with -beta, -n0", eq([sr]+Vr, [s.conj()]+[v.conj() for v in V]) and eq(Vr, form(e.conj(), scale(-1, n0))))
check("A-8 b -> a: transporter is the inverse", eq(flat(mul(quat(sr.re(), [v.im() for v in Vr]), G)), [1, 0, 0, 1]))

print(); print("B. Paths and frames on random spinors"); print("-"*70)
sg = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
def axis_angle(x, y):
    c0 = np.vdot(x, y).real; c = np.array([np.vdot(x, m_@y).imag for m_ in sg]); r = np.linalg.norm(c)
    return -c/r, 2*np.arctan2(r, c0)
rot = lambda n, t, v: v*np.cos(t)+np.cross(n, v)*np.sin(t)+n*(n@v)*(1-np.cos(t))
def triad(x):         # images of e_x, e_y, e_z under the rotation taking e_1 to x
    Q = np.column_stack([x, [-np.conj(x[1]), np.conj(x[0])]])
    return np.array([[np.trace(sg[k]@Q@sg[j]@Q.conj().T).real/2 for k in range(3)] for j in range(3)])
area = lambda x, y, z: 2*np.arctan2(x@np.cross(y, z), 1+x@y+y@z+z@x)     # signed area of a spherical triangle
wrap = lambda t: abs((t+np.pi) % (2*np.pi)-np.pi)
rng = np.random.default_rng(20261223); err = np.zeros(9); used = 0
while used < 3000:
    X, Y = (z/np.linalg.norm(z) for z in rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))
    A, B = triad(X)[2], triad(Y)[2]
    if abs(A@B) > 0.999: continue
    used += 1; w = np.vdot(X, Y); bt = np.angle(w); n, T = axis_angle(X, Y)
    N0 = np.cross(A, B)/np.linalg.norm(np.cross(A, B)); tA, tB = np.cross(N0, A), np.cross(N0, B)
    va, vb = np.cross(n, A), np.cross(n, B); nm, Tm = axis_angle(X, -Y); nr, Tr = axis_angle(Y, X)
    F0, F, FA = triad(Y*np.conj(w)/abs(w)), triad(Y), triad(X)
    err = np.maximum(err, [wrap(np.arctan2(va@N0, va@tA)-bt), wrap(np.arctan2(vb@N0, vb@tB)+bt),
        max(np.abs(rot(n, T, FA[k])-F[k]).max() for k in range(3)),
        wrap(np.arctan2(F[0]@F0[1], F[0]@F0[0])+2*bt),
        max(np.abs(nm+n).max(), abs(Tm-(2*np.pi-T)), np.abs(triad(-Y)-F).max()),
        max(np.abs(nr+n).max(), abs(Tr-T)),
        abs(w-(np.cos(T/2)-1j*np.sin(T/2)*(n@A))),
        abs(np.arccos(np.clip((n-A*(n@A))@tA/np.linalg.norm(np.cross(n, A)), -1, 1))-np.pi/2-bt) if T < np.pi else 0,
        max(abs(area(n, A, B)-T-2*bt), abs(area(-n, B, A)-T+2*bt)) if T < np.pi else 0])
for name, v in zip(["B-1 the arc leaves a at angle +beta", "B-2 the arc reaches b at angle -beta",
        "B-3 the rotation carries the whole triad at a to the one at b", "B-4 triad at b is twisted by -2 beta from the in-phase one",
        "B-5 -psi: opposite axis, angle 2pi - Theta, same triad", "B-6 b -> a: opposite axis, same angle Theta",
        "B-7 s = cos(Theta/2) - i sin(Theta/2) n.a", "B-8 Theta < pi: beta = angle at a of triangle (n, a, b), less pi/2"], err):
    check(f"{name}  (max error {v:.1e}, {used} pairs)", v < 1e-6)
worst = np.zeros(3)
for _ in range(3000):     # Q -> QU, unequal lengths
    Q = rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)); U = np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]
    vecs = lambda M: [np.array([np.vdot(M[:, k], m_@M[:, k]).real for m_ in sg]) for k in (0, 1)]
    (a0, b0), (a1, b1) = vecs(Q), vecs(Q@U/np.sqrt(np.linalg.det(U))); P = a0+b0; L = np.linalg.norm
    worst = np.maximum(worst, [L(a1+b1-P), abs(L(a1)+L(a1-P)-L(a0)-L(b0)),
        abs((L(a1)-L(b1))*(L(a1)+L(b1))-2*(a1-P/2)@P)])
check(f"B-9 Q -> QU keeps a+b; the vertex stays on the ellipsoid with foci 0, a+b  (max error {worst[:2].max():.1e})", worst[:2].max() < 1e-9)
check(f"B-10 equal lengths exactly on the equator (a - P/2).P = 0  (max error {worst[2]:.1e})", worst[2] < 1e-9)
check(f"B-11 Theta < pi: triangles (+-n, a, b) have areas Theta +- 2 beta  (max error {err[8]:.1e})", err[8] < 1e-6)
print("="*70); fails = [n for n, ok in results if not ok]
print(f"SUMMARY: {len(results)-len(fails)}/{len(results)} PASS"+(f"  FAILURES: {fails}" if fails else "  -- all green"))
sys.exit(1 if fails else 0)
