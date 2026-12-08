import geopandas
import libpysal
import numpy
import pytest

from spopt.region import Spenc
from spopt.region.spenclib import SPENC

# Empirical tests
RANDOM_STATE = 123456
# -- Mexican states
pth = libpysal.examples.get_path("mexicojoin.shp")
MEXICO = geopandas.read_file(pth)


class TestSpenc:
    def setup_method(self):
        # Mexico
        self.mexico = MEXICO.copy()
        self.w_mexico = libpysal.weights.Queen.from_dataframe(self.mexico)
        self.default_attrs_mexico = [f"PCGDP{year}" for year in range(1950, 2010, 10)]
        self.non_default_mexico = [0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2]
        self.non_default_mexico += [1, 2, 2, 2, 1, 2, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2]

    def test_spenc_non_defaults(self):
        self.mexico["count"] = 1
        numpy.random.seed(RANDOM_STATE)
        model = Spenc(
            self.mexico,
            self.w_mexico,
            self.default_attrs_mexico,
            random_state=RANDOM_STATE,
            gamma=0,
            n_clusters=3,
        )
        model.solve()

        numpy.testing.assert_equal(model.labels_, self.non_default_mexico)

    def test_spenc_hierarchical_label_assignment(self):
        model = Spenc(
            self.mexico,
            self.w_mexico,
            self.default_attrs_mexico,
            random_state=RANDOM_STATE,
            gamma=0,
            n_clusters=5,
            assign_labels="hierarchical",
        )
        model.solve()

        numpy.testing.assert_equal(model.labels_.shape, (len(self.mexico),))


class TestSPENCHierarchical:
    """Regression tests for pysal/spopt#541."""

    def setup_method(self):
        attrs = [f"PCGDP{year}" for year in range(1950, 2010, 10)]
        self.X = MEXICO[attrs].values
        self.W = libpysal.weights.Queen.from_dataframe(MEXICO).sparse

    def _fit(self, n_clusters, **fit_kw):
        model = SPENC(
            n_clusters=n_clusters,
            assign_labels="hierarchical",
            gamma=0,
            random_state=RANDOM_STATE,
        )
        params = model.get_params()
        model.fit(self.X, self.W, **fit_kw)
        # fitting must not change the estimator's parameters
        assert model.get_params() == params
        return model

    @pytest.mark.parametrize("n_clusters", [2, 5, 8])
    def test_n_regions(self, n_clusters):
        model = self._fit(n_clusters)
        assert model.labels_.shape == (self.X.shape[0],)
        assert len(numpy.unique(model.labels_)) == n_clusters

    def test_refit_same_result(self):
        model = self._fit(5)
        first = model.labels_.copy()
        model.fit(self.X, self.W)
        numpy.testing.assert_array_equal(model.labels_, first)

    def test_inf_no_floor(self):
        # recursion must stop at subgraphs too small to embed
        model = self._fit(numpy.inf)
        assert len(numpy.unique(model.labels_)) > 8

    def test_inf_with_floor(self):
        model = self._fit(numpy.inf, floor=2)
        sizes = numpy.bincount(model.labels_)
        assert len(sizes) > 1
        assert sizes.min() > 2

    def test_floor_weights(self):
        weights = numpy.full(self.X.shape[0], 0.5)
        model = self._fit(numpy.inf, floor=1, floor_weights=weights)
        sizes = numpy.bincount(model.labels_, weights=weights)
        assert sizes.min() > 1

    def test_floor_rejects_every_cut(self):
        model = self._fit(5, floor=len(self.X))
        numpy.testing.assert_array_equal(model.labels_, 0)

    def test_inf_uses_hierarchical_without_mutating(self):
        model = SPENC(n_clusters=numpy.inf, gamma=0, random_state=RANDOM_STATE)
        model.fit(self.X, self.W, floor=2)
        assert model.assign_labels == "discretize"
        assert len(numpy.unique(model.labels_)) > 1

    def test_kmeans_reproducible(self):
        labels = [
            SPENC(n_clusters=4, assign_labels="kmeans", gamma=0, random_state=7)
            .fit(self.X, self.W)
            .labels_
            for _ in range(2)
        ]
        numpy.testing.assert_array_equal(*labels)
