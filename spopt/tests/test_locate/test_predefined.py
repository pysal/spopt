import numpy
import pulp
import pytest

from spopt.locate import PMedian
from spopt.locate.base import predefined_facility_indices

COST = numpy.array(
    [
        [1.0, 5.0, 9.0, 4.0],
        [2.0, 4.0, 8.0, 6.0],
        [9.0, 3.0, 1.0, 7.0],
        [8.0, 6.0, 2.0, 3.0],
        [5.0, 7.0, 6.0, 1.0],
    ]
)
WEIGHTS = numpy.array([10, 20, 30, 40, 50])


class TestPredefinedFacilityIndices:
    def test_boolean_mask(self):
        mask = numpy.array([False, True, False, True])
        numpy.testing.assert_array_equal(predefined_facility_indices(mask, 4), [1, 3])

    def test_indices(self):
        numpy.testing.assert_array_equal(
            predefined_facility_indices(numpy.array([2]), 4), [2]
        )

    def test_column_vector(self):
        mask = numpy.array([[False], [True], [False], [False]])
        numpy.testing.assert_array_equal(predefined_facility_indices(mask, 4), [1])

    def test_binary_integers_warn_and_read_as_mask(self):
        with pytest.warns(FutureWarning, match="as a mask"):
            indices = predefined_facility_indices(numpy.array([0, 1, 0, 1]), 4)
        numpy.testing.assert_array_equal(indices, [1, 3])

    def test_mask_of_wrong_length(self):
        with pytest.raises(ValueError, match="one entry for each"):
            predefined_facility_indices(numpy.array([True, False]), 4)


class TestPredefinedInModels:
    def solved_sites(self, predefined, **kwargs):
        model = PMedian.from_cost_matrix(
            COST,
            WEIGHTS,
            p_facilities=2,
            predefined_facilities_arr=predefined,
            **kwargs,
        )
        model.solve(pulp.PULP_CBC_CMD(msg=False))
        return {j for j, y in enumerate(model.fac_vars) if y.value() > 0.5}

    def test_mask_and_indices_agree(self):
        mask = numpy.array([False, True, False, False])
        assert 1 in self.solved_sites(mask)
        assert self.solved_sites(mask) == self.solved_sites(numpy.array([1]))

    def test_fulfill_uses_the_capacity_of_the_masked_sites(self):
        # with the mask read as indices, the old code summed the capacity
        # of sites 0 and 1 instead of site 3
        capacities = numpy.array([200, 200, 200, 60])
        mask = numpy.array([False, False, False, True])
        sites = self.solved_sites(
            mask, facility_capacities=capacities, fulfill_predefined_fac=True
        )
        assert 3 in sites
