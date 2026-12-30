"""Jeffery orbit of a rigid spheroid in simple shear (SoftFlow 3D).

A spheroid with its symmetry axis in the shear plane tumbles with
    tan(phi) = r tan(gamma t / (r + 1/r))
(Jeffery, Proc. R. Soc. A 102, 161, 1922), so it turns by pi in
pi (r + 1/r) / gamma. This script shears a box between two walls moving at
+-U_w, starts the first body axis along the flow, and times half a turn.

    python validation/3d/jeffery_orbit.py 6,3,3 48 32 0.02        # 2:1 prolate
    python validation/3d/jeffery_orbit.py 10.5,3.5,3.5 64 56 0.02667 40
    python validation/3d/jeffery_orbit.py 3,6,6 48 40 0.02 40      # 1:2 oblate

Arguments: semi-axes a1,a2,a3; ny (gap between the walls); nx; U_w; nz
(default nx). docs/3d/stage5.md lists the results.
"""
import sys

import numpy as np
import softflow_core as sc


def main(argv):
    ax = [float(v) for v in argv[1].split(",")]
    ny, nx, Uw = int(argv[2]), int(argv[3]), float(argv[4])
    nz = int(argv[5]) if len(argv) > 5 else nx
    p = sc.LBFluidParams()
    p.nx, p.ny, p.nz = nx, ny, nz
    p.tau = 1.0
    p.collision = sc.LBCollision.TRT
    F = sc.LBFace
    p.faces = [F.PERIODIC, F.PERIODIC, F.WALL, F.WALL, F.PERIODIC, F.PERIODIC]
    wv = [[0.0, 0.0, 0.0]] * 6
    wv[2], wv[3] = [-Uw, 0.0, 0.0], [Uw, 0.0, 0.0]
    p.wall_velocity = wv
    f = sc.LBFluid_D3Q19(p)
    N = nx * ny * nz
    y = (np.arange(N) // nx) % ny
    f.initializeFields(np.ones(N), Uw * (2 * (y + 0.5) / ny - 1), np.zeros(N), np.zeros(N))
    sus = sc.SphereSuspension_D3Q19(f, sc.SphereParams())
    s = sc.RigidSphere()
    s.center = [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2]
    s.semi_axes = ax
    s.density = 1.0
    sus.addSphere(s)
    gamma = 2 * Uw / ny
    r = ax[0] / ax[1]
    half = np.pi * (r + 1 / r) / gamma
    nu = (p.tau - 0.5) / 3
    print(f"r = {r:g}, gamma = {gamma:.3e}, Re_p = {gamma * max(ax) ** 2 / nu:.2f}, "
          f"Jeffery half turn {half:.0f} steps", flush=True)
    chunk, t, turned, prev, zmax = 50, 0, 0.0, 0.0, 0.0
    while t < 2 * half:
        sus.run(chunk)
        t += chunk
        e = np.array(sus.sphere(0).axis[0])
        phi = np.arctan2(e[1], e[0])
        d = (phi - prev + 1.5 * np.pi) % np.pi - 0.5 * np.pi
        prev = phi
        zmax = max(zmax, abs(e[2]))
        if abs(turned + d) >= np.pi:
            t_half = t - chunk + chunk * (np.pi - abs(turned)) / abs(d)
            q = t_half * gamma / np.pi
            print(f"half turn in {t_half:.0f} steps: {t_half / half:.4f} of Jeffery's; tumbles as an "
                  f"aspect ratio of {(q + np.sqrt(q * q - 4)) / 2:.3f}; out of the shear plane <= {zmax:.1e}")
            return 0
        turned += d
    print("did not turn by pi in twice the Jeffery time")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
