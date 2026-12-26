# LU Factorization

Standalone interactive implementations of **Doolittle's Method** and **Crout's Method** for LU factorization and solving square linear systems ($Ax = b$) in both **Python 3** and **C++17**.

## Overview

Both scripts accept a user-supplied system interactively from standard input (console or online compiler I/O panel), compute the lower and upper triangular factors ($L$ and $U$), solve $Ly = b$ via forward substitution and $Ux = y$ via backward substitution, and verify numerical accuracy.

## Mathematical Background

- **Doolittle's Method:** Factorizes $A = LU$ where $L$ is unit lower triangular ($L_{ii} = 1$). Row $k$ of $U$ is computed before column $k$ of $L$.
- **Crout's Method:** Factorizes $A = LU$ where $U$ is unit upper triangular ($U_{ii} = 1$). Column $j$ of $L$ is computed before row $j$ of $U$.
- **Verification Checks:**
  - Reconstruction error: $\Vert{}A - LU\Vert{}_\infty$
  - Residual error: $\Vert{}Ax - b\Vert{}_\infty$

## Repository Structure

- `lu_solver.py` — Interactive Python 3 implementation using standard library only (no third-party packages required).
- `lu_solver.cpp` — Interactive C++17 implementation using STL containers and exceptions.
- `README.md` — Documentation, usage instructions, and sample input.

## Running the Programs

### Python
```bash
python3 lu_solver.py
