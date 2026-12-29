"""v3.0 stage 1: the 3D fluid from Python (pysoftflow.Fluid3D)."""
import base64
import os
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
if not hasattr(sc, "Fluid3D_D3Q19"):
    pytest.skip("softflow_core built before v3.0 stage 1", allow_module_level=True)

import pysoftflow as sf  # noqa: E402
from pysoftflow.setup import SoftFlowSimulation  # noqa: E402


def _slit(lattice="D3Q19", collision="trt", N=16):
    fl = sf.Fluid3D(1, N, 1, tau=0.8, lattice=lattice, collision=collision)
    fl.boundary(x="periodic", y="wall", z="periodic")
    fl.body_force(1e-6)
    fl.run(12000)
    return fl


@pytest.mark.parametrize("lattice,collision", [("D3Q19", "trt"), ("D3Q19", "bgk"),
                                               ("D3Q19", "regularized"), ("D3Q27", "trt")])
def test_slit_poiseuille(lattice, collision):
    N = 16
    fl = _slit(lattice, collision, N)
    u = fl.velocity()[0, 0, :, 0]
    y = np.arange(N) + 0.5 - N / 2
    mu = fl.viscosity
    exact = 1e-6 / (2 * mu) * ((N / 2) ** 2 - y ** 2)
    err = np.linalg.norm(u - exact) / np.linalg.norm(exact)
    assert err < (1e-6 if collision == "trt" else 5e-3), err   # TRT: parabola exact


def test_shapes_and_mass():
    fl = sf.Fluid3D(6, 5, 4, tau=0.9)
    fl.boundary(x="wall", y="wall", z="wall").body_force(1e-5, 0, -1e-5)
    m0 = fl.total_mass()
    fl.run(200)
    assert fl.density().shape == (4, 5, 6)
    assert fl.velocity().shape == (3, 4, 5, 6)
    assert abs(fl.total_mass() - m0) / m0 < 1e-13
    assert fl.current_step == 200


def test_inlet_outlet_with_profile_and_obstacle():
    nx, ny, nz = 30, 8, 8
    fl = sf.Fluid3D(nx, ny, nz, tau=0.8, collision="trt")
    fl.boundary(x="inlet_outlet", y="wall", z="wall")
    prof = np.full((nz, ny), 0.005)
    fl.inlet(profile=prof)
    mask = np.zeros((nz, ny, nx), bool)
    mask[3:5, 3:5, 12:14] = True
    fl.solid(mask)
    fl.run(6000)
    fluxes = [fl.mass_flux_x(i) for i in range(1, nx - 1)]
    assert np.ptp(fluxes) / np.mean(fluxes) < 1e-6
    assert np.all(fl.velocity()[:, mask] == 0.0)


def test_power_law_lowers_viscosity_where_shear_is_high():
    fl = sf.Fluid3D(1, 16, 1, tau=1.0, collision="trt")
    fl.boundary(y="wall").body_force(1e-4).rheology("power_law", K=0.05, n=0.7, tau_max=5.0)
    fl.run(20000)
    tau = fl.relaxation_time()[0, :, 0]
    assert tau[0] < tau[8]          # thinner at the wall than at the centre
    assert np.all(tau >= 0.505) and np.all(tau <= 5.0)


def test_write_vti_round_trip(tmp_path):
    fl = sf.Fluid3D(4, 3, 2, tau=0.8).boundary(y="wall").body_force(1e-5)
    fl.run(10)
    path = fl.write_vti(str(tmp_path / "f.vti"))
    root = ET.parse(path).getroot()
    assert root.get("type") == "ImageData"
    arrays = {a.get("Name"): a for a in root.iter("DataArray")}
    raw = base64.b64decode(arrays["velocity"].text)
    n = struct.unpack("<Q", raw[:8])[0]
    v = np.frombuffer(raw[8:8 + n], "<f8").reshape(2, 3, 4, 3)
    assert np.allclose(np.moveaxis(v, -1, 0), fl.velocity())


def test_setup_errors():
    with pytest.raises(ValueError):
        sf.Fluid3D(4, 4, 4, lattice="D3Q15")
    with pytest.raises(ValueError):
        sf.Fluid3D(4, 4, 4).boundary(y="inlet_outlet")
    with pytest.raises(ValueError):
        sf.Fluid3D(4, 4, 4).solid(np.zeros((4, 4, 3), bool))
    fl = sf.Fluid3D(4, 4, 4)
    fl.step()
    with pytest.raises(RuntimeError):
        fl.body_force(1e-6)
    with pytest.raises(RuntimeError, match="not in this build"):
        sf.Fluid3D(4, 4, 4, backend="gpu")
    with pytest.raises(NotImplementedError, match="Fluid3D"):
        SoftFlowSimulation().domain(16, 16, nz=16)


def test_serial_and_openmp_same_bits():
    n = sc.max_threads()
    try:
        a = sf.Fluid3D(10, 8, 6, tau=0.7, backend="serial").boundary(y="wall").body_force(1e-5)
        a.run(100)
        b = sf.Fluid3D(10, 8, 6, tau=0.7, backend="openmp", threads=4).boundary(y="wall").body_force(1e-5)
        b.run(100)
        assert np.array_equal(a.velocity(), b.velocity())
    finally:
        sc.set_num_threads(n)
