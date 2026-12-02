import numpy as np
import pytest

from splataudit import init as I

H = W = 8


class Cam:
    def __init__(self, R, t):
        self.R, self.t = R, t
        self.fx = self.fy = 8.0
        self.cx = self.cy = 4.0
        self.width = self.height = W


class Scene:
    def __init__(self, n=3, extent=1.0):
        self.cams = [Cam(np.eye(3), np.zeros(3)) for _ in range(n)]
        self.extent = extent

    def get_camera(self, i):
        return self.cams[i]

    def camera_extent(self, ids):
        return self.extent


def pointmap_at_depth(z, n=3):
    """(n, H, W, 3) points that sit at depth z in every camera of the stub scene."""
    v, u = np.mgrid[0:H, 0:W]
    xyz = np.stack([(u - 4.0) / 8.0 * z, (v - 4.0) / 8.0 * z, np.full_like(u, z, dtype=float)], -1)
    return np.repeat(xyz[None], n, axis=0)


def test_permutation_spread_is_zero_when_passes_agree():
    runs = [pointmap_at_depth(2.0)] * 4
    assert np.allclose(I.permutation_spread(runs, 1.0), 0.0)


def test_permutation_spread_scales_with_the_scene_extent():
    a, b = pointmap_at_depth(2.0), pointmap_at_depth(2.0)
    b[..., 2] += 1.0
    spread = I.permutation_spread([a, a, b, b], scale=2.0)
    # median point sits between the two clusters, so each pass is 0.5 away, over extent 2
    assert np.allclose(spread, 0.25)


def test_rank01_spans_the_unit_interval_in_order():
    r = I.rank01(np.array([5.0, -1.0, 3.0]))
    assert r.min() == 0.0 and r.max() == 1.0
    assert r[1] < r[2] < r[0]


def test_sfm_agreement_is_high_where_the_depths_match():
    sc = Scene()
    xyz = pointmap_at_depth(2.0)
    sfm = pointmap_at_depth(2.0)[0].reshape(-1, 3)[::7]
    a = I.sfm_agreement(sc, [0, 1, 2], xyz, sfm, scale=1.0)
    assert a.shape == (3, H, W)
    assert a.min() > 0.9


def test_sfm_agreement_is_low_where_colmap_says_another_depth():
    sc = Scene()
    xyz = pointmap_at_depth(2.0)
    sfm = pointmap_at_depth(3.0)[0].reshape(-1, 3)[::7]
    a = I.sfm_agreement(sc, [0, 1, 2], xyz, sfm, scale=1.0)
    assert a.max() < 0.1


def test_sfm_agreement_stays_neutral_without_colmap_points():
    sc = Scene()
    a = I.sfm_agreement(sc, [0, 1, 2], pointmap_at_depth(2.0), np.zeros((0, 3)), scale=1.0)
    assert np.allclose(a, 0.5)


def test_sfm_agreement_stays_neutral_beyond_the_radius():
    sc = Scene()
    xyz = pointmap_at_depth(2.0)
    sfm = pointmap_at_depth(3.0)[0].reshape(-1, 3)[:1]  # one point, one pixel
    a = I.sfm_agreement(sc, [0, 1, 2], xyz, sfm, scale=1.0, radius=0)
    assert (a == 0.5).sum() == a.size - 3  # only that pixel in each view is scored


def stub_runs(monkeypatch, conf):
    """Make vggt_pointmap return a fixed pointmap with the confidence we hand it."""
    xyz = pointmap_at_depth(2.0)
    rgb = np.full((3, H, W, 3), 0.5)
    monkeypatch.setattr(I, "vggt_pointmap", lambda scene, ids, order: (xyz, conf, rgb))
    return xyz


def test_cross_view_keeps_the_best_half_by_confidence(monkeypatch):
    sc = Scene()
    conf = np.zeros((3, H, W))
    conf[0] = 1.0  # one view's pixels are the confident ones
    stub_runs(monkeypatch, conf)
    monkeypatch.setattr(I, "sparse_sfm_init", lambda *a: (np.zeros((0, 3)), np.zeros((0, 3))))

    xyz, rgb = I.cross_view_init(sc, [0, 1, 2], keep=0.5, weights=(1.0, 0.0, 0.0))
    assert len(xyz) == pytest.approx(3 * H * W / 2, abs=H * W)
    assert xyz.dtype == np.float32 and rgb.dtype == np.float32


def test_cross_view_adds_the_colmap_points(monkeypatch):
    sc = Scene()
    stub_runs(monkeypatch, np.ones((3, H, W)))
    sfm = np.arange(15, dtype=np.float32).reshape(5, 3)
    monkeypatch.setattr(I, "sparse_sfm_init", lambda *a: (sfm, np.zeros((5, 3), np.float32)))

    with_sfm, _ = I.cross_view_init(sc, [0, 1, 2], keep=0.5, include_sfm=True)
    without, _ = I.cross_view_init(sc, [0, 1, 2], keep=0.5, include_sfm=False)
    assert len(with_sfm) - len(without) == 5
    assert np.isclose(with_sfm[-5:], sfm).all()


def test_cross_view_respects_the_point_cap(monkeypatch):
    sc = Scene()
    stub_runs(monkeypatch, np.ones((3, H, W)))
    monkeypatch.setattr(I, "sparse_sfm_init", lambda *a: (np.zeros((0, 3)), np.zeros((0, 3))))
    xyz, _ = I.cross_view_init(sc, [0, 1, 2], max_points=10, keep=0.0)
    assert len(xyz) == 10


def test_cross_view_survives_a_failed_colmap_run(monkeypatch):
    sc = Scene()
    stub_runs(monkeypatch, np.ones((3, H, W)))

    def boom(*a):
        raise RuntimeError("triangulation produced no points")

    monkeypatch.setattr(I, "sparse_sfm_init", boom)
    xyz, _ = I.cross_view_init(sc, [0, 1, 2], keep=0.5)
    assert len(xyz) > 0


def test_cross_view_is_registered():
    assert "cross_view" in I.INITS
    with pytest.raises(ValueError):
        I.compute_init("cross_views", None, [0], None)


def test_view_orders_enumerates_all_three_view_permutations():
    o = I.view_orders(3)
    assert len(o) == 6 and len(set(o)) == 6
    assert all(sorted(x) == [0, 1, 2] for x in o)


def test_view_orders_samples_when_there_are_many_views():
    o = I.view_orders(12, k=6)
    assert len(o) == 6 and len(set(o)) == 6
    assert all(sorted(x) == list(range(12)) for x in o)
    # the point is a real change of context, not a swap of the last two frames
    assert any(x[:6] != tuple(range(6)) for x in o)


def test_view_orders_is_seeded():
    assert I.view_orders(12, seed=3) == I.view_orders(12, seed=3)
    assert I.view_orders(12, seed=3) != I.view_orders(12, seed=4)
