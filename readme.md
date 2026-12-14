# Lib81256

[![License: GPL v2](https://img.shields.io/badge/License-GPL%20v2-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html)

> **Note:** This project is currently under active development and testing.

![Two-Stream Instability](./doc/cat_eye_50.svg)

Pipi is an adorable yellow Taiwan doggo who takes his duties of going on walkies, keeping watch over the house, and chasing the mailman very seriously!

**Lib81256** is a GPU-based simulation repository that generates GPU kernels dynamically at runtime via LLVM IR for high execution efficiency.
This is orchestrated through the CUDA Driver API using a multi-buffer pipeline, while a Python interface lowers the barrier to entry for simulation setup, testing, and analysis.

Its core workflow, pipi, is a 2D **Particle-in-Cell (PIC)** and **Finite Element Method (FEM)** solver for plasma physics and electromagnetic dynamics.

**Cross-Vendor GPU Modeling**: Currently, the execution pipeline targets NVIDIA GPUs. However, its unified LLVM IR kernel builders lower the barrier to expanding across additional GPU backends—such as AMD, SPIR-V, or custom accelerator targets—from a shared core engine.

The **PIC** solver brings together Leapfrog particle integration with periodic and rebounce boundary handling. It accelerates particle-to-cell search using CSR spatial virtual-grid hashing, pairs charge deposition with periodic node coloring, and solves the field via a Jacobi Poisson solver with electric field evaluation.

- [Installation](doc/installation.md)
- [Build Instructions](#build-instructions)
- [Usage](#usage)

## Architecture & Algorithms
- [**Leapfrog Integration**](doc/leapfrog.md)
- **Spatial Virtual Grid**
- **CSR Hashing**
- **Boundary Conditions**
- **Charge Weighting**
- **2D FEM Poisson & Electric Field Solver**
- **Runtime LLVM IR**
- **CUDA JIT Pipeline**

## Build Instructions

### Prerequisites
- C++20 compiler (e.g., Clang or GCC)
- **LLVM** (with **NVPTX** target support)
- CUDA Driver / Runtime
- Python packages: `pybind11` (and `castxml` + `pygccxml` if regenerating bindings)

### Compilation
Navigate to the repository root, activate the Python virtual environment, and build the shared library using **Make**:
```bash
cd ${WORKSPACE}/Lib81256

# Activate the Python virtual environment
source .venv/bin/activate

# Build the shared library
make -j$(nproc)
```
## Example Usage
See `test/two_stream_instability/` for a complete simulation and post-processing example.

