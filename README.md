<div align="center">

# PINN-GM-III-Eros: 433 Eros Asteroid Gravity Model

**A high-fidelity Physics-Informed Neural Network (PINN) built in JAX/Flax to model the near-surface gravitational field of Asteroid 433 Eros.**

[![JAX](https://img.shields.io/badge/Framework-JAX%20%2F%20Flax-00A67E?style=for-the-badge&logo=google&logoColor=white)](https://github.com/google/jax)
[![C++](https://img.shields.io/badge/Ground_Truth-C%2B%2B%20Polyhedron-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)](https://github.com/ArghyaMondal77/PINN-GM-III-Eros)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly%20WebGL-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Accuracy](https://img.shields.io/badge/Near--Surface_Accuracy-%3E99%25-16A34A?style=for-the-badge)](https://github.com/ArghyaMondal77/PINN-GM-III-Eros)

</div>

---

## Overview

This model serves as an ultra-fast differentiable surrogate for computationally heavy **C++ Polyhedron gravity solvers**, maintaining **>99% accuracy** across all orbital and landing regimes while enabling real-time trajectory optimization and terminal descent simulations for Asteroid 433 Eros.

---

## The Engineering Challenge

Standard point-mass gravity approximations ($GM/r^2$) work accurately in deep space, but break down completely within **5 km** of an irregular asteroid's surface. In this near-surface **"Danger Zone,"** the gravitational field is highly non-uniform—dominated by localized craters, ridges, and saddle regions.

Classical polyhedral integration solves this exact geometry, but evaluating thousands of triangular facets at every timestep is far too slow for real-time onboard flight computers. This project compresses the continuous physics of **Laplace's equation** ($\nabla^2 U = 0$) into a lightweight, auto-differentiable neural network.

---

## Methodology & Physics Architecture

```mermaid
flowchart LR
    A["3D Asteroid Mesh (.obj)<br/>433 Eros Surface Normals"] --> B["Tiered Conformal Sampling<br/>50,000 Points (50m – 15km)"]
    B --> C["JAX / Flax PINN<br/>Predicts Scalar Potential Û(r)"]
    C --> D["Exact Auto-Diff & Boundary Blend<br/>a = −∇Û + Heaviside(μ_scaled)"]
    D --> E["C++ Polyhedron Validation<br/>15,000 Unseen Coordinates"]
```

* **Framework:** JAX, Flax, and Optax for JIT-compiled training and exact higher-order derivatives.
* **Auto-Diff Potential Formulation:** Instead of predicting three independent force components directly (which can violate curl-free conservation), the network predicts a scalar gravitational potential $\hat{U}(\mathbf{r})$. The spatial acceleration vector is derived via exact automatic differentiation:
  $$\mathbf{a} = -\nabla \hat{U}(\mathbf{r})$$
* **Tiered Conformal Sampling:** To prevent volumetric dilution and capture steep crater gradients, 50,000 training coordinates were generated using surface-normal offsets:
  * **Tier 1 (50 m – 1 km):** 50% of samples *(Near-Surface Danger Zone)*
  * **Tier 2 (1 km – 5 km):** 30% of samples *(Transition Regime)*
  * **Tier 3 (5 km – 15 km):** 20% of samples *(Mid-Field Orbital Regime)*
* **Deep-Space Boundary Condition:** Integrated a smooth Heaviside transition calibrated to Eros's scaled gravitational parameter ($\mu_{\text{scaled}}$) to guarantee exact analytical convergence to point-mass physics at high altitudes.

---

## Validation Metrics (Unseen Test Data)

Evaluated across **15,000 completely unseen conformal test coordinates** against a strict C++ Polyhedron ground-truth engine:

| Altitude Tier | Regime | Mean Percent Error (MPE) | Root Mean Sq Error (RMSE) | Relative $L_2$ Error |
| :--- | :--- | :---: | :---: | :---: |
| **Tier 1 (50 m – 1 km)** | Near-Surface Landing | 0.72% | $4.26 \times 10^{-5}\text{ m/s}^2$ | **0.0090** (0.90%) |
| **Tier 2 (1 km – 5 km)** | Transition Zone | 0.46% | $1.62 \times 10^{-5}\text{ m/s}^2$ | **0.0051** (0.51%) |
| **Tier 3 (5 km – 15 km)** | Mid-Field Orbit | 0.41% | $6.58 \times 10^{-6}\text{ m/s}^2$ | **0.0045** (0.45%) |

> *A Relative $L_2$ error below **0.01 (1%)** in the sub-kilometer surface regime meets flight-grade surrogate tolerances for autonomous descent guidance.*

---

## Interactive 3D Visualization

The notebook includes an interactive **Plotly WebGL** visualization that renders predicted gravity vectors directly across the 3D triangular mesh of Asteroid 433 Eros, enabling point-by-point hover inspection comparing the JAX PINN surrogate against the C++ Polyhedron ground truth.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `data/` | 3D `.obj` surface mesh of 433 Eros and generated NumPy conformal sampling arrays. |
| `models/` | Serialized `.msgpack` JAX/Flax model weights for the trained landing surrogate. |
| `notebooks/` | End-to-end Jupyter notebook covering data generation, JAX training loops, validation, and 3D Plotly WebGL rendering. |

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/ArghyaMondal77/PINN-GM-III-Eros.git
cd PINN-GM-III-Eros

# Install dependencies
pip install jax flax optax trimesh plotly scipy
```