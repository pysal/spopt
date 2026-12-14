import platform
import sys
from importlib.metadata import version as pkg_version

import pytest
import pyvrp
from pyvrp.stop import MaxIterations


def test_vrp(dublin_vrp):
    m = dublin_vrp

    print("python:", sys.version)
    print("platform:", platform.platform())
    print("pyvrp:", pyvrp.show_versions())

    m.solve(stop=MaxIterations(100), seed=1234, display=False)

    assert m.result_.is_feasible()

    pyvrp_version = pkg_version("pyvrp")
    print("pyvrp version string:", pyvrp_version)

    # Baselines for PyVRP 0.13.2 and for older PyVRP versions
    expected_solution = 53_541_709 if pyvrp_version == "0.13.2" else 174_502_935

    assert m.result_.cost() == pytest.approx(expected_solution, rel=0.01)
