"""3D Poiseuille flow in a square duct, compared with the series solution.

Run:  python examples/3d/duct_flow.py
Writes duct.vti (open in ParaView) and prints the error of the profile.
"""
import numpy as np
import pysoftflow as sf

N, g = 24, 1e-6
fl = sf.Fluid3D(1, N, N, tau=0.8, collision="trt")
fl.boundary(x="periodic", y="wall", z="wall")
fl.body_force(g)
fl.run(30000)

u = fl.velocity()[0, :, :, 0]                    # (nz, ny)
c = np.arange(N) + 0.5 - N / 2
Z, Y = np.meshgrid(c, c, indexing="ij")
a, mu, s = N / 2, fl.viscosity, 0.0
for n in range(1, 200, 2):
    k = n * np.pi / (2 * a)
    s = s + (-1) ** ((n - 1) // 2) / n ** 3 * (1 - np.cosh(k * Z) / np.cosh(k * a)) * np.cos(k * Y)
exact = 16 * a ** 2 * g / (mu * np.pi ** 3) * s
print(f"L2 relative error: {np.linalg.norm(u - exact) / np.linalg.norm(exact):.2e}")
fl.write_vti("duct.vti")
