"""A heavy capsule settles onto a wall coated with ligands while the fluid
is sheared, with and without adhesion bonds (SoftFlow 3D, stage 4).

The same commands as in 2D: particle_type, gravity, interaction, adhesion,
lubrication, moving_wall. With bonds the capsule slows to about a fifth of
the speed it slides at without them. A few seconds on 4 cores.
"""
from pysoftflow import SoftFlowSimulation


def run(adhesion: bool):
    s = SoftFlowSimulation().domain(24, 20, 20, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.particle_type("cell", model="wlc", G_s=0.02, density=2.0)
    s.particle("cell", center=(11.5, 5.6, 9.5), radius=4)
    s.gravity(0.0, -2e-5, apply_to="particles")
    s.interaction("particle-wall", style="dem", epsilon=1e-3, r_cut=1.5, damping_normal=0.01)
    s.lubrication()
    if adhesion:
        s.adhesion(wall_adhesion=True, wall_k_on=0.05, wall_k_off=1e-4, wall_k_bond=0.2, d_bond=2.0,
                   F_crit=0.05, receptor_spacing=0.7, wall_receptor_spacing=0.7, k_on=0.0)
    s.moving_wall(0.01, 0.0)
    for _ in range(10):
        s.run(250)
        bonds = len(s.get_adhesion_bonds()) if adhesion else 0
        print(f"  step {s.current_step:5d}  bonds {bonds:3d}  capsule speed {s.particle_velocities()[0, 0]:.2e}")
    return s.particle_velocities()[0, 0]


if __name__ == "__main__":
    print("with adhesion")
    v1 = run(True)
    print("without")
    v0 = run(False)
    print(f"speed ratio with / without bonds: {v1 / v0:.2f}")
