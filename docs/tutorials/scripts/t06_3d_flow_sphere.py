"""Tutorial 6: the same commands in 3D. A square duct, then a sphere in it.

    OMP_NUM_THREADS=4 python t06_3d_flow_sphere.py
"""
import numpy as np

from pysoftflow import SoftFlowSimulation

N, g, tau = 24, 2e-6, 0.8                      # 24 fluid nodes across the duct
mu = (tau - 0.5) / 3.0


def duct(nx):
    sim = SoftFlowSimulation()
    sim.domain(nx, N + 2, N + 2, dim=3)        # walls are the first and last node layers
    sim.boundary(x="periodic", y="wall", z="wall")
    sim.fluid(tau=tau, collision="trt")
    sim.body_force(g)
    return sim


# 1. Flow alone, against the series solution
sim = duct(3)
sim.run(6000)
u = sim.fluid_velocity()[0, 1:-1, 1:-1, 1]     # (nz, ny) inside the walls
c = np.arange(N) + 0.5 - N / 2
Z, Y = np.meshgrid(c, c, indexing="ij")
a, s = N / 2, 0.0
for n in range(1, 200, 2):
    k = n * np.pi / (2 * a)
    s = s + (-1) ** ((n - 1) // 2) / n ** 3 * (1 - np.cosh(k * Z) / np.cosh(k * a)) * np.cos(k * Y)
exact = 16 * a ** 2 * g / (mu * np.pi ** 3) * s
print(f"duct: centre speed {u.max():.4e}, relative L2 error {np.linalg.norm(u - exact) / np.linalg.norm(exact):.2e}")

# 2. A neutrally buoyant rigid sphere released on the axis
sim = duct(48)
sim.particle_type("bead", is_rigid=True, density=1.0)
sim.particle("bead", center=(12, 12.5, 12.5), radius=4)
sim.output("vtk", directory="out_t06", interval=2000)      # fluid_*.vti, spheres_*.vtp
sim.run(6000)
x, v = sim.particle_positions()[0], sim.particle_velocities()[0]
print(f"sphere: y = {x[1]:.3f}, z = {x[2]:.3f}, speed {v[0]:.4e} = {v[0] / u.max():.3f} of the empty duct's centre speed")
