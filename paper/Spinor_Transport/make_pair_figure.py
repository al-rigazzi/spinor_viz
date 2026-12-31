"""Generator for pair_ellipsoid.png: what the first measurement does to the
second spin, for three values of the concurrence. Every arrow is computed from
the state, and asserts stop the build if it leaves the drawn ellipse.
Usage: python3 make_pair_figure.py"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
EPS = np.array([[0, 1], [-1, 0]], dtype=complex)
CA, CB, CK, CP = '#0072B2', '#D55E00', '#8896a5', '#444444'

def outcome(c, xi):
    """Probability times Bloch vector of the second spin, first found along xi."""
    z = np.einsum('j,jk->k', xi.conj(), c)
    return np.array([np.vdot(z, m @ z).real for m in SG])

def arrow(ax, p, q, c, lw, z, ms=13, al=1):
    ax.annotate('', q, p, zorder=z, arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, alpha=al,
                                                    shrinkA=0, shrinkB=0, mutation_scale=ms))
def text(ax, p, t, c='k', fs=18, ha='center', bbox=dict(fc='white', ec='none', pad=.8)):
    ax.text(*p, t, color=c, fontsize=fs, ha=ha, va='center', zorder=20, bbox=bbox)

fig, A = plt.subplots(1, 3, figsize=(14, 5.6))
for ax, C, name in zip(A, (1.0, 0.6, 0.2), ('(a) maximally entangled', '(b) partly entangled', '(c) nearly a product')):
    r = np.sqrt(1 - C*C)
    # state sqrt((1+r)/2) |down,up> - sqrt((1-r)/2) |up,down>: second spin has Bloch vector +r z, U = 1
    c = np.array([[0, -np.sqrt((1-r)/2)], [np.sqrt((1+r)/2), 0]])
    ang = np.radians(np.arange(15, 375, 30))                 # directions a', in the x-z plane, 30 degrees apart
    tips = []
    for t in ang:
        xi = np.array([np.cos((t+np.pi)/2), np.sin((t+np.pi)/2)])     # first spin along a = -a'
        w = outcome(c, xi); assert abs(w[1]) < 1e-12
        tips.append([w[2], w[0]])                            # horizontal axis along r
    tips = np.array(tips); O, F = np.zeros(2), np.array([r, 0])
    assert np.allclose(np.linalg.norm(tips, axis=1) + np.linalg.norm(tips - F, axis=1), 1)
    assert np.allclose(((tips[:, 0] - r/2)/.5)**2 + (tips[:, 1]/(C/2))**2, 1)
    s = np.linspace(0, 2*np.pi, 300)
    ax.fill(r/2 + .5*np.cos(s), C/2*np.sin(s), fc='#f4f7fa', ec='#9aa5b1', lw=1.4, zorder=0)
    k = 2                                                    # highlighted outcome, and the opposite one
    for i, w in enumerate(tips):
        if i not in (k, (k+6) % 12): arrow(ax, O, w, CK, 1.5, 3)
    w = tips[k]; assert np.allclose(w + tips[(k+6) % 12], F)
    arrow(ax, O, w, CA, 3.2, 8, 18)
    if np.linalg.norm(tips[(k+6) % 12]) > .02: arrow(ax, O, tips[(k+6) % 12], CB, 3.2, 8, 18)
    ax.plot(*zip(w, F), c=CB, lw=2.2, ls='--', zorder=7)
    ax.plot(*O, 'o', c='k', ms=8, zorder=12)
    if r > 0:
        ax.plot(*F, 'o', mfc='white', mec='k', mew=2, ms=9, zorder=12)
        text(ax, [.853, 0] if C > .5 else F + [0, -.17], r'$\mathbf{r}$', fs=19, bbox=None)
    text(ax, [.004, -.15] if C == 1 else [-.055, 0] if C > .5 else [0, -.17], r'$0$', fs=16, bbox=None)
    y0, x0 = -.62, r/2 + .57
    ax.annotate('', (r/2-.5, y0), (r/2+.5, y0), arrowprops=dict(arrowstyle='<->', color=CP, lw=1.4, shrinkA=0, shrinkB=0))
    text(ax, (r/2, y0), r'$1$', CP, 18)
    ax.annotate('', (x0, -C/2), (x0, C/2), arrowprops=dict(arrowstyle='<->', color=CP, lw=1.4, shrinkA=0, shrinkB=0))
    text(ax, (x0+.03, 0), rf'$\mathcal{{C}}={C:g}$', CP, 18, ha='left')
    ax.set_title(name, fontsize=19); ax.set_aspect('equal'); ax.axis('off')
    ax.set_xlim(r/2-.56, r/2+.86); ax.set_ylim(-.7, .56)
fig.subplots_adjust(left=.005, right=.995, top=.92, bottom=.01, wspace=.02)
fig.savefig('pair_ellipsoid.png', dpi=200, bbox_inches='tight')
print('pair_ellipsoid.png written')
