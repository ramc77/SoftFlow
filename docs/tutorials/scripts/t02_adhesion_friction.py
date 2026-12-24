"""Tutorial 2: sticky capsules, a sticky pillar and static friction."""
import os
from pysoftflow import SoftFlowSimulation
from pysoftflow.quicklook import render_frame, write_png

out = "out_t02"
os.makedirs(out, exist_ok=True)

sim = SoftFlowSimulation()
sim.domain(nx=200, ny=70)
sim.boundary(x="periodic", y="wall")
sim.obstacle("circle", center=(110, 35), radius=10)      # obstacle 0
sim.fluid(tau=0.8)
sim.body_force(fx=3e-6)
sim.particle_type("cell", model="skalak", G_s=0.03)
sim.region("feed", x=(20, 90), y=(12, 58))
sim.generate("cell", count=10, region="feed", radius=6.0, seed=3)

# Static friction: a contact holds up to mu_s * F_n before it slides.
sim.interaction("particle-particle", style="dem", damping_normal=0.2,
                friction_coeff=0.4, static_friction_coeff=0.5)
sim.interaction("particle-obstacle", style="dem", damping_normal=0.2,
                friction_coeff=0.4, static_friction_coeff=0.5)

# Adhesion: receptors every 1.0 along each membrane, ligands every 2.0 on the
# pillar. d_bond must reach across the contact gap kept by repulsion
# (about r_cut = 3.5 by default). Each receptor and ligand holds one bond (surface densities, so the
# stickiness does not change when you refine the membrane).
sim.adhesion(k_on=0.01, k_off=0.0005, k_bond=0.005, d_bond=4.0, F_crit=0.02,
             receptor_spacing=1.0, obstacle_adhesion=True, obstacle_ligand_spacing=2.0,
             obstacle_k_on=0.01, obstacle_k_off=0.0005)
sim.seed(5)
sim.output(directory=out, interval=0)
sim.initialize()

adh = sim.core.adhesion()
for step in range(1, 30001):
    sim.step()
    if step % 5000 == 0:
        kinds = [(b.a.kind.name, b.b.kind.name) for b in adh.getBonds()]
        n_obs = sum("Obstacle" in k for k in kinds)
        print(f"step {step}: {adh.getNumBonds()} bonds ({n_obs} to the pillar), "
              f"{sim.core.numActiveContacts()} frictional contacts")
write_png(render_frame(sim.core, scale=4, periodic_x=200), f"{out}/adhesion.png")
