# Spinor Visualization

> [!NOTE]
> **This is a personal project.**

Interactive visualization of spinors using the **dihedral representation**.

This project provides tools to visualize and understand spinors — mathematical objects that represent quantum mechanical spin states and rotations in 3D space. The construction starts from half-angle chords in 2D and promotes them to two dihedral faces in 3D: circles on a sphere whose areas give the component weights and whose oriented markers give the component phases.

## Features

- **Spinor Mathematics**: Core functions for spinor operations, Pauli matrices, and SU(2) rotations
- **SU(2) Transport**: The unique transporter between two spinors, in-phase (Pancharatnam) lifts, and geometric phases
- **Pairs of Spins**: Entangled pairs as transporters, with joint probabilities read from face areas or from one shared random ray, polarized light as a triplet, and the exchange of a photon
- **Lorentz Transformations**: The transporter between two spin frames, its 4×4 matrix, the light rays it leaves in place, and the screws (boost and turn) around two rays
- **Dirac Spinors**: The classical quantities S, P, j, j₅ and M read from a pair of light rays, and the six Lounesto classes
- **Many Spins and Levels**: Patterns of linked rings, transporters on graphs, and the Born rule as volumes of a split simplex
- **2D Visualization**: Planar half-angle chords and 2D projections
- **3D Visualization**: Interactive 3D plots showing the full spinor geometry
- **Interactive Notebooks**: Jupyter notebooks with widgets to explore:
  - Rotation axis and angle controls
  - Animated spinor evolution
  - Complex number representations

## Installation

```bash
# Clone the repository
git clone https://github.com/al-rigazzi/spinor_viz.git
cd spinor_viz

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e .
```

## Quick Start

```python
import numpy as np
from spinor_viz import Spinor, plot_spinor_3d

# Create a spinor
s = Spinor.from_angles(theta=np.pi/3, phi=np.pi/4)

# Visualize it
plot_spinor_3d(s)
```

## Notebooks

Launch Jupyter Lab to explore the interactive notebooks:

```bash
jupyter lab notebooks/
```

Available notebooks:
1. **01_spinor_basics.ipynb** - Introduction to the dihedral representation
2. **02_rotations.ipynb** - Interactive exploration of spinor rotations
3. **03_animations.ipynb** - Animated spinor evolution under rotation
4. **04_quantum_gates.ipynb** - Single-qubit gates and their action on spinors
5. **05_fermion_propagator.ipynb** - The fermion propagator seen through pairs of null vectors, and Compton scattering as a hyperbolic triangle, and the propagator as a sum over paths
6. **06_entangled_pairs.ipynb** - Singlet, triplet and entanglement of two spins, with the dihedral faces drawn between the two measurements, a random ray that gives the same chances, the polarization of light as a triplet next to its Poincaré sphere, and an exchanged photon as two spinor threads
7. **07_rings_graphs_simplices.ipynb** - Entanglement of many spins as linked rings and as transporters on graphs, and the Born rule for any number of levels
8. **08_screws_dirac_spinors.ipynb** - Lorentz transformations as screws around two light rays, a charge in a uniform field, a Dirac spinor as a wedge of two rays, what the Dirac equation says about its two halves, where the spin of a Majorana particle points, and what the sum of two spinors is

## Mathematical Background

A spinor $\psi = \begin{pmatrix} \psi_\uparrow \\ \psi_\downarrow \end{pmatrix}$ can be parameterized by three half-angles:

- $\theta/2$: Polar angle (determines ratio of up/down components)
- $\phi/2$: Azimuthal angle (overall phase difference)
- $\alpha/2$: Overall phase, equal to minus the mean of the two component phases

The geometric construction maps these to objects on a sphere, where:
- The sphere has radius $u = \psi^\dagger\psi$, and its equator is the reference circle
- The two dihedral faces are circles of radius $u\cos(\theta/2)$ and $u\sin(\theta/2)$, parallel to the bisector planes of the dihedral angle $\theta$ between the equator and the plane normal to the Bloch vector
- Each face carries an arrow whose angle from the hinge is the argument of the matching component, so $\psi$ and $-\psi$ differ by a half-turn of both arrows

Pass `placement="central"` to the plotting functions to draw both faces as great circles through the center instead. Face areas then no longer encode the component weights.

## Transport Between Spinors

```python
from spinor_viz import Spinor, transporter, lift_phase

a, b = Spinor.random(0), Spinor.random(1)
g = transporter(a, b)          # the unique SU(2) matrix with g @ a = b

# Geometric phase of a closed loop of latitude: minus half the solid angle
theta = 1.1
loop = [Spinor.from_angles(theta, 2 * np.pi * k / 400) for k in range(400)]
print(lift_phase(loop), -np.pi * (1 - np.cos(theta)))
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## References

- Based on MATLAB code for spinor visualization
- Geometric interpretation of spinors and the Hopf fibration
