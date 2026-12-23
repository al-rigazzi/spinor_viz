"""Generator for transport_arcs.png: the transporter between two decorated
spinors, drawn on the sphere. Every curve and frame is computed from the
spinors, and asserts stop the build if a drawn angle disagrees with the text.
Usage: python3 make_transport_figure.py"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
CA, CB, CG, CP, CM, CK = '#0072B2', '#D55E00', '#009E73', '#CC3377', '#6A3D9A', '#444444'
O = np.zeros(3)

def rot(n, t, v): return v*np.cos(t)+np.cross(n, v)*np.sin(t)+n*(n@v)*(1-np.cos(t))
def bilinears(x, y): return np.vdot(x, y), np.array([np.vdot(x, m@y) for m in SG])
def spinor(n):
    t, f = np.arccos(n[2]), np.arctan2(n[1], n[0])
    return np.array([np.cos(t/2)*np.exp(-.5j*f), np.sin(t/2)*np.exp(.5j*f)])
def triad(x):
    """Frame carried by a spinor: two tangent vectors and the Bloch vector."""
    Q = np.column_stack([x, [-np.conj(x[1]), np.conj(x[0])]])
    return np.array([[np.trace(SG[k]@Q@SG[j]@Q.conj().T).real/2 for k in range(3)] for j in range(3)])
def path(x, y, k=300):
    """Path of the Bloch vector of x under the transporter from x to y."""
    s, V = bilinears(x, y); r = np.linalg.norm(V.imag)
    return np.array([rot(-V.imag/r, t, triad(x)[2]) for t in np.linspace(0, 2*np.arctan2(r, s.real), k)])

# Scene: the viewer looks along -z; a and b are 2h apart
h, tilt, beta = np.radians(48), np.radians(30), np.radians(40)
Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
a, b = Rx@[-np.sin(h), 0, np.cos(h)], Rx@[np.sin(h), 0, np.cos(h)]
n0 = np.cross(a, b)/np.sin(2*h); ta = np.cross(n0, a); m = (a+b)/np.linalg.norm(a+b)
phi = spinor(a); F = triad(phi)
phi = phi*np.exp(-.5j*np.arctan2(ta@F[1], ta@F[0]))       # first tangent arrow along the geodesic
psi0 = spinor(b); w = np.vdot(phi, psi0); psi0 = psi0*np.conj(w)/abs(w)
psi = np.exp(1j*beta)*psi0
s, V = bilinears(phi, psi)
P = path(phi, psi); v = P[1]-P[0]
assert np.allclose(triad(phi)[0], ta) and np.allclose(P[-1], b)
assert abs(np.arctan2(v@n0, v@ta)-beta) < 1e-2 and np.isclose(np.angle(s), beta) and np.isclose(abs(s), np.linalg.norm(a+b)/2)
assert np.allclose(V, np.exp(1j*beta)*(m-1j*np.sin(h)*n0))
F0, F1 = triad(psi0), triad(psi)
assert np.isclose(np.arctan2(F1[0]@F0[1], F1[0]@F0[0]), -2*beta) and np.allclose(triad(-psi), F1)

def line(ax, pts, c, lw=2, ls='-', z=5, al=1):
    pts = np.asarray(pts); back = pts[:, 2] < -1e-9
    for hide, zz, k in ((back, z, 1), (~back, 1, .3)):     # far side is faded
        q = pts[:, :2].copy(); q[hide] = np.nan
        ax.plot(*q.T, c=c, lw=lw, ls=ls, zorder=zz, alpha=al*k, solid_capstyle='round')
def arrow(ax, p, q, c, lw=2, z=8, al=1, ms=15, ls='-'):
    ax.annotate('', q[:2], p[:2], zorder=z, arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, alpha=al, shrinkA=0, shrinkB=0, mutation_scale=ms, ls=ls))
def text(ax, p, t, c='k', fs=19, ha='center'):
    ax.text(p[0], p[1], t, color=c, fontsize=fs, ha=ha, va='center', zorder=20, bbox=dict(fc='white', ec='none', alpha=.75, pad=.6))
def go(ax, pts, c, lw=3.2, at=.5):
    line(ax, pts, c, lw, z=6); i = int(at*(len(pts)-1))
    arrow(ax, pts[i-3], pts[i+3], c, lw, al=1 if pts[i, 2] > 0 else .4, ms=22, z=7)
def frame(ax, x, c, al=1):
    f = triad(x); n = f[2]; t = np.linspace(0, 2*np.pi, 60)
    disk = n+.13*(np.outer(np.cos(t), f[0])+np.outer(np.sin(t), f[1]))
    ax.fill(*disk[:, :2].T, fc=c, alpha=.18*al, zorder=7)
    arrow(ax, n, n+.34*f[0], c, 3.2, z=10, al=al); arrow(ax, n, n+.26*f[1], c, 1.5, z=9, al=.8*al, ms=11)
    ax.plot(*n[:2], 'o', c=c, ms=7, zorder=11, alpha=al)
def ends(ax):
    text(ax, a+[-.14, .13, 0], r'$\mathbf{a}$', CA, 22); text(ax, b+[.07, .24, 0], r'$\mathbf{b}$', CB, 22)
def angle(ax, p, r, u, w_, t1): line(ax, [p+r*(np.cos(t)*u+np.sin(t)*w_) for t in np.linspace(0, t1, 40)], 'k', 1.7, z=12)

fig, A = plt.subplots(2, 2, figsize=(13, 12.2)); A = A.ravel()
for ax, t in zip(A, ('(a) In at a, through the center, out at b', '(b) The phase is the direction of departure',
                     '(c) The sign is which way round', '(d) The complex vector V')):
    ax.set_title(t, fontsize=19); ax.set_aspect('equal'); ax.axis('off')
for ax in A[:3]:
    ax.add_patch(plt.Circle((0, 0), 1, fc='#f4f7fa', ec='#9aa5b1', lw=1.2, zorder=0)); ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.05, 1.05)

ax = A[0]; geo = path(phi, psi0)
ax.fill(*np.vstack([O, geo])[:, :2].T, fc=CG, alpha=.12, zorder=2)
arrow(ax, 1.4*a, a, CA, 2.8); arrow(ax, a, O, CA, 2.8); arrow(ax, O, b, CB, 2.8); arrow(ax, b, 1.4*b, CB, 2.8)
go(ax, geo, CG); line(ax, [a, b], CK, 1.6, '--'); line(ax, [O, (a+b)/2], CK, 1.8, ':')
frame(ax, phi, CA); frame(ax, psi0, CB); ax.plot(0, 0, 'o', c='k', ms=7, zorder=12)
arrow(ax, O, .55*n0, 'k', 1.6); text(ax, .64*n0, r'$\mathbf{n}_0$')
text(ax, [-.09, .08], r'$O$'); text(ax, (a+b)/4, r'$|s|$', CK, 18); ends(ax)

ax = A[1]
for d in range(0, 360, 20): line(ax, path(phi, np.exp(1j*np.radians(d))*psi0), '#8896a5', .9, al=.6, z=3)
line(ax, geo, CG, 2.2, '--'); go(ax, P, CP)
u0 = np.cos(beta)*ta+np.sin(beta)*n0; arrow(ax, a, a+.5*u0, CP, 2.4)
angle(ax, a, .3, ta, n0, beta); text(ax, a+.43*(np.cos(beta/2)*ta+np.sin(beta/2)*n0), r'$\beta$', fs=22)
angle(ax, b, .24, F0[0], F0[1], -2*beta); text(ax, b+.5*(np.cos(beta)*F0[0]-np.sin(beta)*F0[1]), r'$-2\beta$')
ax.plot(*a[:2], 'o', c=CA, ms=8, zorder=11); frame(ax, psi0, CB, .4); frame(ax, psi, CB); ends(ax)

ax = A[2]; L = path(phi, -psi); go(ax, P, CP); go(ax, L, CM, at=.55); frame(ax, phi, CA); frame(ax, psi, CB); ends(ax)
text(ax, P[150]+[0, .14, 0], r'$g:\ \varphi\to\psi$', CP); text(ax, L[150]+[0, .15, 0], r'$-g:\ \varphi\to-\psi$', CM)

ax = A[3]; ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.17, 1.27); t = np.linspace(0, 2*np.pi, 200)
ax.plot(np.cos(t), np.sin(h)*np.sin(t), c='#8896a5', lw=1.4, zorder=2)
flat = lambda w_: np.array([w_@m, w_@n0])
arrow(ax, [-1.2, 0], [1.25, 0], '#555555', 1); arrow(ax, [0, -1.0], [0, 1.02], '#555555', 1)
text(ax, [1.35, 0], r'$\hat{\mathbf{m}}$'); text(ax, [0, 1.11], r'$\mathbf{n}_0$')
r, i = flat(V.real), flat(V.imag); z = np.zeros(2)
arrow(ax, z, r, CP, 3.4, ms=22); arrow(ax, z, i, CP, 3.4, ms=22, ls='--')
arrow(ax, z, -r, CM, 3.4, ms=22); arrow(ax, z, -i, CM, 3.4, ms=22, ls='--')
text(ax, r+[.2, .2], r'$\mathrm{Re}\,\mathbf{V}$'+'\n'+r'$\psi$, reversed', CP, 17); text(ax, i+[.2, -.2], r'$\mathrm{Im}\,\mathbf{V}$'+'\n'+r'$\psi$', CP, 17)
text(ax, -r+[-.2, -.2], r'$-\mathrm{Re}\,\mathbf{V}$'+'\n'+r'$-\psi$', CM, 17); text(ax, -i+[-.2, .2], r'$-\mathrm{Im}\,\mathbf{V}$'+'\n'+r'$-\psi$, reversed', CM, 17)
fig.tight_layout(h_pad=1.5, w_pad=1); fig.savefig('transport_arcs.png', dpi=200, bbox_inches='tight')
print(f"transport_arcs.png written: |s| = {abs(s):.4f}, beta = {np.degrees(beta):.0f} deg")
