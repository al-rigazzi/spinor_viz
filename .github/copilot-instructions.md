# Spinor Visualization Project

This Python project provides interactive visualization of spinors using the dihedral representation.

## Project Structure

- `spinor_viz/` - Core Python package
  - `core.py` - Spinor mathematics (Pauli matrices, rotations)
  - `geometry.py` - Dihedral faces and phase markers
  - `transport.py` - SU(2) transporters and geometric phases
  - `momentum.py` - Momenta as pairs of null vectors, propagator poles
  - `lorentz.py` - Spin frames, their transporter, Lorentz transformations, and screws around two light rays
  - `dirac.py` - Dirac spinors as pairs of light rays, their bilinears and Lounesto classes, and the pole and flag of a spinor at rest
  - `compton.py` - Compton scattering and its hyperbolic triangle
  - `paths.py` - The 3D Euclidean propagator as a sum over spinor chains
  - `pairs.py` - Pairs of spins, entanglement as a transporter, joint probabilities, polarized light, photon exchange
  - `networks.py` - Many spins and levels: rings, graphs and simplices
  - `visualization.py` - 2D and 3D plotting utilities
- `notebooks/` - Interactive Jupyter notebooks
- `tests/` - Unit tests

## Development Guidelines

- Use NumPy for numerical operations
- Use Matplotlib for 2D plots, Plotly for 3D interactive visualizations
- Use ipywidgets for interactive notebook controls
- Follow PEP 8 style guidelines
- Document functions with docstrings
- If prompted to create a venv, use Python 3.13

## Running the Project

```bash
pip install -e .
jupyter lab notebooks/
```
