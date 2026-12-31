# Figure Generation Guide for Spinor Visualization Paper

This document explains how to generate the figures for the spinor visualization paper using the Python `spinor_viz` package.

## Prerequisites

- Python 3.9+ with a working LaTeX installation (`newtxtext`, `newtxmath`, `bm`)
- The `spinor_viz` package installed in development mode (`pip install -e .` from the repository root)
- Dependencies: NumPy, Matplotlib, Plotly

## Generation Script

All paper figures are generated to `paper/Spinor_Viz/viz_figures/` by a single script:

```bash
python paper/Spinor_Viz/meta/generate_figures_py.py
```

Individual figure generators can also be called from Python:

```python
from paper.Spinor_Viz.meta.generate_figures_py import (
    generate_planar_chords,
    generate_hyperchords_3d,
    generate_spinor_2d,
    generate_anim_summaries,
)
```

---

## Figures

### Figure 1: Planar Chords (`generate_planar_chords`)
- **Outputs:** `planar_chords_theta_py.png`, `planar_chords_theta_pi_py.png`
- Two panels showing the planar half-angle chord construction at angles $\vartheta$ and $\vartheta + \pi$.

### Figure 2: Annotated 3D Dihedral Schematic (`generate_hyperchords_3d`)
- **Output:** `hyperchords_3d_py.png`
- 3D dihedral construction for $\vartheta = \pi/3$, $\varphi = \pi/4$ at view angles `(25, 15)`, annotated with callout labels for $Q$, $P_\uparrow$, $P_\downarrow$, $\bm{v}$, $c_\uparrow$, $c_\downarrow$, and $e$.

### Figure 3: 2D Projections (`generate_spinor_2d`)
- **Outputs:** `spinor2d_circles_py.png` (Circle mode), `spinor2d_ellipses_py.png` (Ellipse mode, package default)

### Figure 4: Z-Rotation Sequence (`generate_anim_summaries`)
- **Output:** `anim_z_summary_py.png`
- $2 \times 4$ composite grid (3D view on top row, 2D circle mode on bottom row) at $\omega = 0, \pi, 2\pi, 3\pi$ under $e^{-i\omega\sigma_z/2}$ from $\vartheta = \pi/3, \varphi = \pi/4$, showing $\bm{\xi}(2\pi) = -\bm{\xi}(0)$ marker reversal.

### Figure 5: Y-Rotation Sequence (`generate_anim_summaries`)
- **Output:** `anim_y_summary_py.png`
- $2 \times 4$ composite grid (3D view on top row, 2D circle mode on bottom row) at $\omega = 0, \pi/2, \pi, 2\pi$ under $e^{-i\omega\sigma_y/2}$ starting from $|{\uparrow}\rangle$, showing Born-area transfer between $c_\uparrow$ and $c_\downarrow$ and $2\pi$ marker reversal.

---

## Visual Encoding (Wong Colorblind-Friendly Palette)

| Element | Color | Hex | Style / Marker |
|---|---|---|---|
| Upper dihedral face $c_\uparrow$ | Teal / bluish-green | `#009E73` | Linewidth `3.0`, contact `▲` ($P_\uparrow$) |
| Lower dihedral face $c_\downarrow$ | Orange | `#E69F00` | Linewidth `1.5`, contact `▼` ($P_\downarrow$) |
| Marker, real part | Blue | `#0072B2` | Solid (`> 0`) / dashed (`< 0`) |
| Marker, imaginary part | Vermillion | `#D55E00` | Solid (`> 0`) / dashed (`< 0`) |
| Bloch vector $\bm{v}$ | Reddish-purple | `#CC79A7` | Arrow from origin |
| Shared point $Q$ & hinge | Black | `#000000` | `●` at $Q$; `○` at hinge phase zero |

---

## Jupyter Notebooks

Interactive exploration of all visualizations is available via the Jupyter notebooks in `notebooks/`. The [README](../../../README.md#notebooks) lists them.
