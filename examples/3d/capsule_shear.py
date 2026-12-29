"""A neo-Hookean capsule in simple shear (SoftFlow 3D, stage 3).

Ca = mu gamma R / G_s. At small Ca the theory gives D = 25 Ca / 12
(Barthes-Biesel & Rallison 1981); at radius 6 the immersed boundary makes
D about 13% larger, at radius 12 about 6% (docs/3d/stage3.md).

    python examples/3d/capsule_shear.py [Ca] [radius]
"""
import sys

from pysoftflow import SoftFlowSimulation

Ca = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
R = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
L = int(round(8 * R))                    # walls 8 radii apart
gamma = 5e-4 * 6.0 / R                   # same membrane time in steps at every radius
mu = 1.0 / 6.0                           # tau = 1

sim = SoftFlowSimulation()
sim.domain(L, L + 2, L, dim=3)           # y walls: rows 0 and L + 1, gap L
sim.boundary(x="periodic", y="wall", z="periodic")
sim.fluid(tau=1.0, collision="trt")
sim.moving_wall(top_velocity=gamma * L / 2, bottom_velocity=-gamma * L / 2)
sim.particle_type("cap", model="neo_hookean", G_s=mu * gamma * R / Ca)
sim.particle("cap", center=(L / 2 - 0.5, (L + 1) / 2, L / 2 - 0.5), radius=R)
sim.output("vtk", directory="capsule_shear_out", interval=int(1.0 / gamma))
for k in range(6):                       # gamma t = 0.5, 1, ..., 3
    sim.run(int(0.5 / gamma))
    D, angle = sim.capsule_deformation("xy")[0]
    print(f"gamma t = {0.5 * (k + 1):.1f}: D = {D:.4f}, angle/pi = {angle / 3.141592653589793:.4f}, "
          f"volume {sim.capsule_volumes()[0]:.5f}")
print(f"small-Ca theory 25 Ca / 12 = {25 * Ca / 12:.4f}")
