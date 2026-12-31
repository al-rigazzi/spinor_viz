"""Generator for holonomy_loop.png. Marker angles are the ACTUAL decoration
phases of the F-6 Pancharatnam lift; an assert fails the build if the drawn
endpoint disagrees with the tested value Phi_lift = -Omega/2. Shipped per
Blue round 3 (a prior package claimed assert-guarded regeneration without
shipping this file). Usage: python3 make_holonomy_figure.py"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
    'mathtext.fontset': 'stix',
})

def sp(t, p):
    return np.array([np.exp(-1j * p / 2) * np.cos(t / 2), np.exp(1j * p / 2) * np.sin(t / 2)])

th0 = 1.1
N = 3200
ps = [sp(th0, 2 * np.pi * k / N) for k in range(N)]
lift = [ps[0]]
for k in range(1, N + 1):
    q = ps[k % N]
    ov = np.vdot(lift[-1], q)
    lift.append(q * np.exp(-1j * np.angle(ov)))
gam = [np.angle(np.vdot(ps[k % N], lift[k])) for k in range(N + 1)]
Om = 2 * np.pi * (1 - np.cos(th0))
Phi = gam[-1]
assert abs(np.angle(np.exp(1j * (Phi + Om / 2)))) < 1e-5, "drawn endpoint disagrees with tested Phi_lift=-Omega/2"

fig = plt.figure(figsize=(7.2, 5.6))
ax = fig.add_subplot(111, projection='3d')
u = np.linspace(0, 2 * np.pi, 36)
v = np.linspace(0, np.pi, 18)
ax.plot_wireframe(
    np.outer(np.cos(u), np.sin(v)),
    np.outer(np.sin(u), np.sin(v)),
    np.outer(np.ones_like(u), np.cos(v)),
    color='#bfc9d1', lw=0.45, alpha=0.65,
)
ph = np.linspace(0, 2 * np.pi, 200)
ax.plot(
    np.sin(th0) * np.cos(ph),
    np.sin(th0) * np.sin(ph),
    np.cos(th0) * np.ones_like(ph),
    color='#1a5276', lw=2.3,
)
vv = np.linspace(0, th0, 12)
ax.plot_surface(
    np.outer(np.cos(u), np.sin(vv)),
    np.outer(np.sin(u), np.sin(vv)),
    np.outer(np.ones_like(u), np.cos(vv)),
    color='#aed6f1', alpha=0.28, lw=0,
)

def frame(phi):
    n = np.array([np.sin(th0) * np.cos(phi), np.sin(th0) * np.sin(phi), np.cos(th0)])
    e1 = np.array([-np.sin(phi), np.cos(phi), 0.0])
    e2 = np.array([np.cos(th0) * np.cos(phi), np.cos(th0) * np.sin(phi), -np.sin(th0)])
    return n, e1, e2

Nk = 8
for k in range(Nk + 1):
    phi = 2 * np.pi * k / Nk
    nvec, e1, e2 = frame(phi)
    alpha = gam[int(round(k * N / Nk))]
    tt = np.linspace(0, 2 * np.pi, 36)
    r = 0.16
    disk = np.array([nvec + r * (np.cos(t) * e1 + np.sin(t) * e2) for t in tt])
    last = (k == Nk)
    col = '#c0392b' if last else ('#7f8c8d' if k > 0 else '#1e8449')
    ax.add_collection3d(
        Poly3DCollection([disk], facecolor=col, alpha=0.30 if last else 0.20, edgecolor=col, lw=1.1)
    )
    a = r * 1.5 * (np.cos(alpha) * e1 + np.sin(alpha) * e2)
    ax.quiver(
        nvec[0], nvec[1], nvec[2], a[0], a[1], a[2],
        color=col, lw=2.4 if (k == 0 or last) else 1.4, arrow_length_ratio=0.35,
    )

ax.text(
    0.0, 0.0, 1.12,
    rf'north-cap solid angle $\Omega = 2\pi(1-\cos\vartheta_0) = {Om:.3f}$',
    fontsize=11, ha='center', va='bottom', color='#1a5276',
)
ax.text2D(
    0.88, 0.56,
    'start marker (green)\nreturn marker (red)\n'
    + rf'$\Phi_{{\rm lift}} = -\frac{{1}}{{2}}\Omega = {Phi:.3f}\ \mathrm{{rad}}$',
    transform=ax.transAxes,
    fontsize=10.5, ha='left', va='center',
    bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.5),
)

ax.set_xlim(-0.88, 0.88)
ax.set_ylim(-0.88, 0.88)
ax.set_zlim(-0.88, 0.94)
ax.set_axis_off()
ax.view_init(elev=24, azim=-55)
ax.set_box_aspect((1, 1, 0.96))
fig.subplots_adjust(left=0.0, right=0.76, bottom=0.0, top=0.96)
fig.savefig('holonomy_loop.png', dpi=400, bbox_inches='tight', pad_inches=0.06)
print(f"holonomy_loop.png written: Phi_lift = {Phi:+.4f} = -Omega/2 = {-Om/2:+.4f}")
