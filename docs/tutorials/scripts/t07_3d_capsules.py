"""Tutorial 7: a deformable capsule and a red cell in shear (3D).

    OMP_NUM_THREADS=4 python t07_3d_capsules.py
"""
from pysoftflow import SoftFlowSimulation

L, R, gamma, mu = 48, 6.0, 5e-4, 1.0 / 6.0     # tau = 1


def shear_box():
    sim = SoftFlowSimulation()
    sim.domain(L, L + 2, L, dim=3)             # walls are rows 0 and L + 1
    sim.boundary(x="periodic", y="wall", z="periodic")
    sim.fluid(tau=1.0, collision="trt")
    sim.moving_wall(top_velocity=gamma * L / 2, bottom_velocity=-gamma * L / 2)
    return sim


centre = (L / 2 - 0.5, (L + 1) / 2, L / 2 - 0.5)

# 1. A neo-Hookean capsule at capillary number Ca = mu gamma R / G_s
Ca = 0.05
sim = shear_box()
sim.particle_type("cap", model="neo_hookean", G_s=mu * gamma * R / Ca)
sim.particle("cap", center=centre, radius=R)
for k in range(1, 5):
    sim.run(int(0.5 / gamma))
    D, angle = sim.capsule_deformation("xy")[0]
    print(f"capsule  gamma t = {0.5 * k:.1f}: D = {D:.3f}, angle/pi = {angle / 3.14159265:.3f}, "
          f"volume/V0 = {sim.capsule_volumes()[0]:.4f}")

# 2. A red cell: biconcave shape, nearly incompressible membrane, viscous inside
sim = shear_box()
G_s = mu * gamma * R / 0.1
sim.particle_type("rbc", model="skalak", shape="rbc", G_s=G_s, C_skalak=100.0,
                  k_bend=0.0025 * G_s * R * R, k_area=G_s, viscosity_ratio=5.0)
sim.viscosity_contrast(update_interval=5)
sim.particle("rbc", center=centre, radius=R)
sim.ibm(membrane_iterations=4)                 # stiff membrane (C = 100): semi-implicit force
sim.output("vtk", directory="out_t07", interval=1000)      # capsules_*.vtp
sim.run(2000)
print(f"red cell gamma t = 1.0: D = {sim.capsule_deformation('xy')[0][0]:.3f}, "
      f"volume/V0 = {sim.capsule_volumes()[0]:.4f}")
