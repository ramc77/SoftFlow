"""A red cell in simple shear (SoftFlow 3D, stage 4).

With its disk in the shear plane, a red cell with an inner fluid five times
more viscous tumbles at low shear (Ca = 0.05); with equal viscosities at high
shear (Ca = 1) it tank-treads and swings (docs/3d/stage4.md).

    python examples/3d/red_cell_shear.py [Ca] [viscosity_ratio]
"""
import sys

import numpy as np

from pysoftflow import SoftFlowSimulation

Ca = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
lam = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
R, gamma, mu = 8.0, 5e-4, 1.0 / 6.0
nx, ny, nz = 64, 40, 32
G_s = mu * gamma * R / Ca
kappa = 0.0025 * G_s * R * R              # kappa / (G_s R^2) of a human red cell

sim = SoftFlowSimulation()
sim.domain(nx, ny + 2, nz, dim=3)         # y walls: rows 0 and ny + 1, gap ny
sim.boundary(x="periodic", y="wall", z="periodic")
sim.fluid(tau=1.0, collision="trt")
sim.moving_wall(top_velocity=gamma * ny / 2, bottom_velocity=-gamma * ny / 2)
sim.particle_type("rbc", model="skalak", shape="rbc", G_s=G_s, C_skalak=100.0,
                  k_bend=kappa, k_area=G_s, viscosity_ratio=lam)
sim.viscosity_contrast(update_interval=1)
sim.particle("rbc", center=(nx / 2 - 0.5, (ny + 1) / 2, nz / 2 - 0.5), radius=R, num_nodes=2562)
sim.initialize()
# turn the cell so its axis lies along y (a rigid turn: the membrane energy does not change);
# the disk then tumbles in the shear plane
c = sim._fluid3d.spheres.capsule(0)
x = np.array(c.positions)
mid = x.mean(axis=0)
d = x - mid
c.positions = [list(mid + [p[0], p[2], -p[1]]) for p in d]
sim.output("vtk", directory="red_cell_shear_out", interval=int(1.0 / gamma))
for k in range(20):                      # gamma t = 0.5, 1, ..., 10
    sim.run(int(0.5 / gamma))
    D, angle = sim.capsule_deformation("xy")[0]
    print(f"gamma t = {0.5 * (k + 1):4.1f}: D = {D:.3f}, angle/pi = {angle / np.pi:+.3f}, "
          f"volume {sim.capsule_volumes()[0]:.4f}")
