"""v2.0.3: viscosity_contrast() no longer warns that it has no effect."""
import warnings

from pysoftflow import SoftFlowSimulation


def test_viscosity_contrast_does_not_warn():
    sim = SoftFlowSimulation()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.viscosity_contrast(enabled=True, update_interval=1)
    assert sim._viscosity_contrast_config == {"enabled": True, "update_interval": 1}
