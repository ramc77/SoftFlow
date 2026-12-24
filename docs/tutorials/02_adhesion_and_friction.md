# Tutorial 2: sticky, frictional particles

Capsules stick to each other and to a sticky pillar, and contacts resist
sliding. Red lines in the picture are bonds.

![Bonds between capsules and to the pillar](../media/v12_adhesion_snapshot.png)

Script: [`scripts/t02_adhesion_friction.py`](scripts/t02_adhesion_friction.py)
(about 2 minutes).

## Static friction

```python
sim.interaction("particle-particle", style="dem", damping_normal=0.2,
                friction_coeff=0.4, static_friction_coeff=0.5)
sim.interaction("particle-obstacle", style="dem", damping_normal=0.2,
                friction_coeff=0.4, static_friction_coeff=0.5)
```

Each contact carries a tangential spring (Cundall-Strack). It holds until the
tangential force reaches `static_friction_coeff` x normal force, then slides
at `friction_coeff` x normal force. This is what lets an arch of particles
stand still in a constriction. The v1.1 law (kinetic only) is still
available as `friction_model="kinetic"`.

![Incline test](../media/v12_static_friction_incline.svg)

Below mu / tan(theta) = 1 both laws slide at the analytic rate. Above it the
Cundall-Strack spring holds the capsule, while the v1.1 kinetic law flips sign
every step and lets it slide as if there were no friction.

## Adhesion with receptors and ligands

```python
sim.adhesion(k_on=0.01, k_off=0.0005, k_bond=0.005, d_bond=4.0, F_crit=0.02,
             receptor_spacing=1.0, obstacle_adhesion=True, obstacle_ligand_spacing=2.0,
             obstacle_k_on=0.01, obstacle_k_off=0.0005)
```

| Parameter | Meaning |
|---|---|
| `receptor_spacing` | One receptor per this arc length of membrane |
| `k_on` | Binding rate of a free receptor with a free partner within `d_bond` |
| `k_off`, `F_crit` | Bell unbinding: k_off exp(F / F_crit) |
| `k_bond` | Bond spring constant (bonds pull, they do not push) |
| `d_bond` | Capture distance. **Must reach across the contact gap held by repulsion** (about `r_cut`, 3.5 by default); SoftFlow warns if it is shorter |
| `obstacle_adhesion` | Ligands on obstacles, every `obstacle_ligand_spacing` |

Because receptors are spaced by arc length and each holds one bond, the
stickiness does not change when you refine the membrane:

![Bond number vs node count](../media/v12_adhesion_mesh.svg)

Count bonds during a run:

```python
adh = sim.core.adhesion()
kinds = [(b.a.kind.name, b.b.kind.name) for b in adh.getBonds()]   # Capsule / Wall / Obstacle
print(adh.getNumBonds(), sum("Obstacle" in k for k in kinds))
```

**Try:** set `obstacle_adhesion=False` and see the cluster leave the pillar;
set `bond_model="catch_slip"` for catch bonds.
