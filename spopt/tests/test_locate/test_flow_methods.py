import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from spopt.locate.flow import FRLM


@pytest.fixture(params=[(None, "ac_pc", "combination"), (50, "combination", "ac_pc")])
def model_method(request):
    capacity, allowed, alternate = request.param
    network = csr_matrix([[0, 5, 0], [5, 0, 5], [0, 5, 0]])
    flows = pd.DataFrame({"origin": [0], "destination": [2], "volume": [10]})
    model = FRLM.from_flow_dataframe(
        network=network, flows=flows, p_facilities=2, vehicle_range=30, capacity=capacity
    )
    return model, allowed, alternate


def test_auto_and_matching_method(model_method):
    model, allowed, _ = model_method
    auto = model.generate_path_refueling_combinations()
    explicit = model.generate_path_refueling_combinations(method=allowed)
    assert auto == explicit
    assert set(explicit) == ({"k", "a"} if allowed == "ac_pc" else {(0, 2)})


def test_invalid_method_raises(model_method):
    model, _, _ = model_method
    with pytest.raises(ValueError, match="method must be"):
        model.generate_path_refueling_combinations(method="invalid")


def test_mismatched_method_leaves_state_unchanged(model_method):
    model, _, alternate = model_method
    previous = model.use_ac_pc
    with pytest.raises(ValueError, match="does not support"):
        model.generate_path_refueling_combinations(method=alternate)
    assert model.use_ac_pc is previous
