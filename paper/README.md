# Papers

| Folder | Title | Scope |
|--------|-------|-------|
| `Spinor_Viz/` | Geometric Visualization of Two-Dimensional Spinors in R³ | How to draw a spinor: the dihedral representation, its rendering algorithm, and this package |
| `Spinor_Transport/` | Spinors as endpoint data for transport: a metric construction | What two spinors determine: SU(2) and SL(2,C) transporters, holonomy, and Dirac bilinears |

## Conventions

Both papers use the same phase split, face normals and marker rule: a marker
makes the angle arg(component) with the directed hinge `z × n`, counterclockwise
about the face normal.

They place the face circles differently. `Spinor_Viz` shifts the faces so that
their areas give the Born weights (`placement="offset"`, the package default).
`Spinor_Transport` draws great circles through the center
(`placement="central"`).

## Building

LaTeX with REVTeX 4.2 is required. On macOS, `brew install texlive` provides it.

```bash
# Figures and PDF of the visualization paper
python paper/Spinor_Viz/meta/generate_figures_py.py
cd paper/Spinor_Viz && latexmk -pdf spinor_visualization.tex

# Transport paper: PDF, then its regression suites and layout checks
cd paper/Spinor_Transport && latexmk -pdf spinor_transport_production.tex
python suites/verify_spinor_transport.py
python suites/verify_arc_picture.py
python suites/verify_pair_transporter.py
python suites/verify_dirac_invariants.py
python suites/verify_holomorphic_pencil.py
python suites/gate_tex_xref.py spinor_transport_production.tex --release
```

`Spinor_Transport/` comes from release r29 of the manuscript. Ten
things changed, so its hash differs from the one pinned in the r29 package:

- "Hyperchord circles" are now called "face circles".
- The dihedral representation is credited to the visualization paper, with a
  note on why the circles are placed differently.
- The identity matrix uses `\mathds{1}`. `\mathbb{1}` printed a wrong symbol.
- Page 10 is shortened so that its footnote no longer overruns the page number.
- New subsection "Arcs, twists, and the two directions" with Fig. 1. Its formulas
  are checked by `suites/verify_arc_picture.py`, partly in exact symbolic
  arithmetic, and `make_transport_figure.py` draws the figure.
- New remark "The rhombus for unequal lengths", checked by the same suite. Its
  formula and its ellipsoid are credited to earlier work, with four new references.
- The phase formula behind the arc picture is credited to polarization optics,
  with six new references, and so is its construction from two spherical
  triangles (Kurzynowski, Woźniak and Szarycz, 2011). Only its reading as a
  departure angle is listed as not encountered in the literature survey.
- New subsection "Two spins: the pair state as a transporter" with Fig. 3: a
  maximally entangled pair is a rotation, and partial entanglement adds a boost
  of rapidity ω with concurrence 1/cosh ω. Its ingredients are credited to
  earlier work, with eight new references. Checked by
  `suites/verify_pair_transporter.py`; `make_pair_figure.py` draws the figure.
- An exactness and conciseness pass: corrected statements in the proof of
  Theorem 1, the ray-loop proposition (now with a proof), the overlap-chain bound
  and the Dirac bracket's phase, and repeated
  passages removed. Commentary moved out of the theorem statements, the Chern
  number material moved to an appendix, and the discussion of boosts of Weyl
  spinors dropped.
- The author block has a new affiliation line and contact address.
- Unified section-scoped numbering for theorems, lemmas, propositions,
  corollaries, definitions and remarks; reorganized Section III (hinge
  characterization placed before tilt and angle laws), Section IV (discrete
  $O(N^{-2})$ Pancharatnam overlap chains and $H$ versus $H^*$ holonomies
  grouped with closed ray-loop holonomy), Section V (timelike Weyl-pair
  intervals and the unequal-length ellipsoid placed ahead of the two-spin
  transporter subsection), and Section VI (streamlined Dirac frame, Fierz
  null-parallelogram, and Lounesto singular-strata dictionary); cleaned up
  Fig. 2 (`make_holonomy_figure.py`) and tightened the abstract and
  introduction while keeping every verification gate (`verify_*.py`,
  `blue_checks_gate.py`, and `gate_tex_xref.py --release`) green.
