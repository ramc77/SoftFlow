"""3D Poiseuille flow in a square duct, compared with the series solution.

The same commands as a 2D channel; domain(..., dim=3) makes them 3D.
As in 2D, walls are the first and last node layers, so a domain of N + 2
nodes holds a duct N lattice units wide.

Run:  python examples/3d/duct_flow.py
Writes duct.vti (open in ParaView) and prints the error of the profile.
"""
import numpy as np
from pysoftflow import SoftFlowSimulation

N, g = 24, 1e-6
sim = SoftFlowSimulation()
sim.domain(3, N + 2, N + 2, dim=3)            # D3Q19; lattice="D3Q27" also works
sim.boundary(x="periodic", y="wall", z="wall")
sim.fluid(tau=0.8, collision="trt")
sim.body_force(g)
sim.run(30000)

u = sim.fluid_velocity()[0, 1:-1, 1:-1, 1]    # (nz, ny) inside the walls
c = np.arange(N) + 0.5 - N / 2
Z, Y = np.meshgrid(c, c, indexing="ij")
a, mu, s = N / 2, (0.8 - 0.5) / 3, 0.0
for n in range(1, 200, 2):
    k = n * np.pi / (2 * a)
    s = s + (-1) ** ((n - 1) // 2) / n ** 3 * (1 - np.cosh(k * Z) / np.cosh(k * a)) * np.cos(k * Y)
exact = 16 * a ** 2 * g / (mu * np.pi ** 3) * s
print(f"L2 relative error: {np.linalg.norm(u - exact) / np.linalg.norm(exact):.2e}")
sim.write_vtk("duct.vti")
