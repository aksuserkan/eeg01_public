import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp

from eeg02.graph_features import NAMES, features, graph_features


def test_against_networkx():
    g = nx.barabasi_albert_graph(120, 3, seed=1)
    f = dict(zip(NAMES, graph_features(sp.csr_matrix(nx.to_numpy_array(g)))))
    assert f["clustering"] == pytest.approx(nx.average_clustering(g))
    assert f["transitivity"] == pytest.approx(nx.transitivity(g))
    assert f["assortativity"] == pytest.approx(nx.degree_assortativity_coefficient(g))
    assert sum(v for k, v in f.items() if k.startswith("deg_") and k[4].isdigit()) == pytest.approx(1)


@pytest.mark.parametrize("kind", ["nvg", "hvg"])
def test_affine_invariant(kind):
    x = np.random.default_rng(0).standard_normal(4096)
    np.testing.assert_allclose(features(x, kind), features(8 * x + 4, kind))
