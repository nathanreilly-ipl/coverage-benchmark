import numpy as np
import pytest

from coverage_benchmark.metrics import knn, vendi


def euclid(A, B):
    return np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0.0))


def cosine_dist(A, B):
    return 1.0 - A @ B.T


def expected_coverage(n_ref, n_syn, k):
    """Same distribution: a reference ball misses every synthetic point iff the k nearest of the
    other n_ref - 1 + n_syn points are all reference points (exchangeable, any distribution)."""
    p_miss = np.prod([(n_ref - 1 - i) / (n_ref - 1 + n_syn - i) for i in range(k)])
    return 1.0 - p_miss


def test_kth_neighbour_distance_matches_brute_force_across_chunks():
    X = np.random.default_rng(0).normal(size=(50, 3))
    D = euclid(X, X)
    np.fill_diagonal(D, np.inf)
    want = np.sort(D, axis=1)[:, 2]
    np.testing.assert_allclose(knn.kth_neighbour_distance(X, euclid, k=3, chunk=7), want)


def test_kth_neighbour_needs_more_than_k_points():
    with pytest.raises(ValueError):
        knn.kth_neighbour_distance(np.zeros((5, 2)), euclid, k=5)


def test_same_distribution_scores_near_expectation():
    rng = np.random.default_rng(1)
    ref, syn = rng.normal(size=(1000, 8)), rng.normal(size=(1000, 8))
    res = knn.prdc(ref, syn, euclid, k=5, chunk=256)
    assert res.coverage == pytest.approx(expected_coverage(1000, 1000, 5), abs=0.02)
    assert res.density == pytest.approx(1.0, abs=0.1)
    assert res.precision > 0.9 and res.recall > 0.9


def test_disjoint_sets_score_zero():
    rng = np.random.default_rng(2)
    ref, syn = rng.normal(size=(300, 4)), rng.normal(size=(300, 4)) + 100.0
    res = knn.prdc(ref, syn, euclid, k=5)
    assert (res.coverage, res.density, res.precision, res.recall) == (0.0, 0.0, 0.0, 0.0)
    assert not res.ref_covered.any()


def test_dropped_mode_halves_coverage_and_recall():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(500, 4)), rng.normal(size=(500, 4)) + 50.0
    ref = np.vstack([a, b])
    syn = rng.normal(size=(1000, 4))                     # only mode a
    res = knn.prdc(ref, syn, euclid, k=5)
    assert res.coverage == pytest.approx(0.5, abs=0.03)
    assert res.recall == pytest.approx(0.5, abs=0.03)
    assert res.precision > 0.9
    assert not res.ref_covered[500:].any()


def test_nearest_synthetic_point_per_reference_point():
    ref = np.array([[0.0], [1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    syn = np.array([[0.1], [10.1], [50.0], [51.0], [52.0]])
    res = knn.prdc(ref, syn, euclid, k=2)
    assert res.ref_nearest.tolist() == [0, 0, 0, 0, 1, 1, 1]
    np.testing.assert_allclose(res.ref_nearest_distance[[0, 4]], [0.1, 0.1])


def test_matched_decision_is_a_draw_of_its_size_per_photo():
    rng = np.random.default_rng(7)
    ref, syn = rng.normal(size=(900, 4)), rng.normal(size=(60, 4)) * 0.8
    d = knn.decide(ref, syn, euclid, k=5, rule="matched")
    assert d.ref_sample == 60 and d.k == knn.matched_k(5, 900, 60)
    assert d.k == pytest.approx((5 - 1 / 3) * 899 / 59, rel=0.05)      # the same share of the reference as 5 of 60
    assert (d.covered == (d.closer < d.k)).all() and (d.covered == (d.chance >= 0.5)).all()
    draws = [knn.prdc(ref[rng.permutation(900)[:60]], syn, euclid, k=5).coverage for _ in range(300)]
    assert d.chance.mean() == pytest.approx(np.mean(draws), abs=3 * np.std(draws) / np.sqrt(300) + 0.005)
    f = knn.decide(ref, syn, euclid, k=5, rule="full")                  # k on the whole reference: stricter
    assert f.k == 5 and f.chance is None and f.covered.mean() < d.covered.mean()
    np.testing.assert_array_equal(f.covered, knn.prdc(ref, syn, euclid, k=5).ref_covered)


def test_matched_decision_at_matched_size_is_the_full_decision():
    rng = np.random.default_rng(8)
    ref, syn = rng.normal(size=(50, 3)), rng.normal(size=(80, 3))
    assert knn.matched_k(4, 50, 50) == 4
    a, b = knn.decide(ref, syn, euclid, 4, "matched"), knn.decide(ref, syn, euclid, 4, "full")
    np.testing.assert_array_equal(a.covered, b.covered)
    np.testing.assert_allclose(a.radius, b.radius)
    with pytest.raises(ValueError):
        knn.decide(ref, syn, euclid, 4, "nearest")


def test_matched_draws_reference_subsamples_and_ceiling():
    rng = np.random.default_rng(4)
    ref, syn = rng.normal(size=(600, 6)), rng.normal(size=(200, 6))
    labels = np.where(np.arange(600) % 2, "odd", "even")
    out = knn.matched(ref, syn, euclid, k=5, repeats=4, seed=0, labels=labels)
    assert out["ref_sample"] == 200 and out["repeats"] == 4
    want = expected_coverage(200, 200, 5)
    assert out["metrics"]["coverage"]["mean"] == pytest.approx(want, abs=0.04)
    assert out["ceiling"]["coverage"]["mean"] == pytest.approx(want, abs=0.04)
    assert set(out["by_label"]) == {"even", "odd"}
    assert sum(v["drawn"] for v in out["by_label"].values()) == 4 * 200


def test_matched_without_room_for_a_ceiling():
    rng = np.random.default_rng(5)
    out = knn.matched(rng.normal(size=(30, 3)), rng.normal(size=(20, 3)), euclid, k=3, repeats=3)
    assert out["ceiling"] is None and "ceiling_note" in out


def test_matched_whole_reference_runs_once():
    rng = np.random.default_rng(6)
    out = knn.matched(rng.normal(size=(20, 3)), rng.normal(size=(40, 3)), euclid, k=3, repeats=5)
    assert out["ref_sample"] == 20 and out["repeats"] == 1


def _greedy_brute_force(D, n):
    D = D.copy()
    out = []
    for _ in range(min(n, *D.shape)):
        i, j = np.unravel_index(np.argmin(D), D.shape)
        out.append((int(i), int(j), float(D[i, j])))
        D[i, :] = np.inf
        D[:, j] = np.inf
    return out


@pytest.mark.parametrize("n,chunk", [(5, 7), (12, 100), (40, 3)])
def test_closest_pairs_equal_global_greedy(n, chunk):
    rng = np.random.default_rng(9)
    syn, ref = rng.normal(size=(30, 4)), rng.normal(size=(25, 4))
    got = knn.closest_pairs(syn, ref, euclid, n, chunk)
    want = _greedy_brute_force(euclid(syn, ref), n)
    assert [(i, j) for i, j, _ in got] == [(i, j) for i, j, _ in want]
    assert len({i for i, _, _ in got}) == len(got) == len({j for _, j, _ in got})


def test_vendi_identical_and_orthogonal():
    assert vendi.from_kernel(np.ones((6, 6))) == pytest.approx(1.0)
    assert vendi.from_kernel(np.eye(6)) == pytest.approx(6.0)
    assert vendi.from_features(np.eye(6)) == pytest.approx(6.0)


def test_vendi_features_path_equals_kernel_path():
    X = np.random.default_rng(7).normal(size=(40, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    via_kernel = vendi.vendi(X, similarity=lambda A, B: A @ B.T)
    via_features = vendi.vendi(X, similarity=None, kernel_features=lambda A: A)
    assert via_features == pytest.approx(via_kernel, rel=1e-9)


def test_cosine_distance_works_as_a_metric_input():
    X = np.random.default_rng(8).normal(size=(200, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    res = knn.prdc(X[:100], X[100:], cosine_dist, k=5)
    assert 0.0 < res.coverage <= 1.0
