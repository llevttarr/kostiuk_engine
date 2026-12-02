import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

INITS = ("random", "sparse_sfm", "dense_mvs", "foundation", "cross_view")
SEEDED_INITS = {"random"}
VGGT_MODEL = "facebook/VGGT-1B"

FSGS_SFM = {  # tools/colmap_llff.py (CPU-safe: octave -1 upsamples 2000->4000px)
    "max_image_size": 2000,
    "max_num_features": 16384,
    "estimate_affine_shape": False,
    "domain_size_pooling": False,
    "guided_matching": False,
    "max_num_matches": 32768,
    "ba_local_max_num_iterations": 40,
    "ba_local_max_refinements": 3,
    "ba_global_max_num_iterations": 100,
    "num_threads": 2,
}
SMOKE_SFM = {
    **FSGS_SFM,
    "max_image_size": 1008,
    "max_num_features": 8192,
    "estimate_affine_shape": False,
    "domain_size_pooling": False,
    "guided_matching": False,
    "num_threads": 2,
}


def init_path(cache, dataset, scene, split_stem, init, seed):
    tag = init + (f"_s{seed}" if init in SEEDED_INITS else "")
    return Path(cache) / "inits" / dataset / scene / split_stem / f"{tag}.ply"


def build_init(name, scene, train_ids, split_stem, seed, cache, overwrite=False):
    """Compute (or reuse) an init, returns its stats dict."""
    import fcntl

    ply = init_path(cache, scene.dataset, scene.name, split_stem, name, seed)
    meta = ply.with_suffix(".json")
    if meta.exists() and ply.exists() and not overwrite:
        cached = json.loads(meta.read_text())
        if cached["status"] == "ok":
            return cached

    ply.parent.mkdir(parents=True, exist_ok=True)
    with open(ply.with_suffix(".lock"), "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            if meta.exists() and ply.exists() and not overwrite:
                cached = json.loads(meta.read_text())
                if cached["status"] == "ok":
                    return cached

            stats = {
                "dataset": scene.dataset,
                "scene": scene.name,
                "split": split_stem,
                "init": name,
                "seed": seed if name in SEEDED_INITS else None,
                "train": scene.names(train_ids),
            }
            if name in ("sparse_sfm", "dense_mvs"):
                stats["sfm_settings"] = sfm_settings(scene.dataset)
            t0 = time.time()
            try:
                xyz, rgb = compute_init(name, scene, train_ids, seed, cache, split_stem)
                write_ply(ply, xyz, rgb)
                stats.update(status="ok", **init_quality(scene, train_ids, xyz))
            except NotImplementedError as e:
                stats.update(status="not_implemented", error=str(e))
            except Exception as e:
                stats.update(status="failed", error=f"{type(e).__name__}: {e}")
            stats["seconds"] = round(time.time() - t0, 2)
            tmp_meta = meta.with_name(f".tmp_{os.getpid()}_{meta.name}")
            tmp_meta.write_text(json.dumps(stats, indent=1) + "\n")
            os.replace(tmp_meta, meta)
            return stats
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def get_init(name, scene, train_ids, split_stem, seed, cache):
    """Cached init for training, built first if missing."""
    stats = build_init(name, scene, train_ids, split_stem, seed, cache)
    if stats["status"] != "ok":
        raise RuntimeError(f"init {name} unavailable: {stats['status']} {stats.get('error', '')}")
    assert stats["train"] == scene.names(train_ids), f"cached {name} built from other train views"
    return read_ply(init_path(cache, scene.dataset, scene.name, split_stem, name, seed))


def compute_init(name, scene, train_ids, seed, cache=None, split_stem=None):
    """(xyz (N, 3), rgb (N, 3) in [0, 1]) float32, from the train views only."""
    if name == "random":
        return random_init(scene, train_ids, 0 if seed is None else seed)
    if name == "sparse_sfm":
        return sparse_sfm_init(scene, train_ids)
    if name == "dense_mvs":
        return dense_mvs_init(scene, train_ids)
    if name == "foundation":
        return foundation_init(scene, train_ids)
    if name == "cross_view":
        return cross_view_init(scene, train_ids, cache=cache, split_stem=split_stem)
    raise ValueError(f"unknown init {name}")


def init_quality(scene, train_ids, xyz, cell=8):
    """Point count + coverage: share of cell x cell pixel blocks hit by a projected point."""
    cov = []
    for iid in train_ids:
        cam = scene.get_camera(iid)
        pc = xyz @ cam.R.T + cam.t
        pc = pc[pc[:, 2] > 1e-6]
        u = cam.fx * pc[:, 0] / pc[:, 2] + cam.cx
        v = cam.fy * pc[:, 1] / pc[:, 2] + cam.cy
        inside = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        gw, gh = -(-cam.width // cell), -(-cam.height // cell)
        cells = np.unique((v[inside] // cell).astype(int) * gw + (u[inside] // cell).astype(int))
        cov.append(len(cells) / (gw * gh))
    return {
        "n_points": len(xyz),
        "coverage": round(float(np.mean(cov)), 4),
        "coverage_per_view": [round(float(c), 4) for c in cov],
    }


def random_init(scene, train_ids, seed, n_points=100_000):
    rng = np.random.default_rng(seed)
    near, far = scene.bounds
    which = rng.integers(0, len(train_ids), n_points)
    xyz = np.empty((n_points, 3))
    for j, iid in enumerate(train_ids):
        cam = scene.get_camera(iid)
        m = which == j
        u = rng.uniform(0, cam.width, m.sum())
        v = rng.uniform(0, cam.height, m.sum())
        z = rng.uniform(near, far, m.sum())
        pc = np.stack([(u - cam.cx) / cam.fx * z, (v - cam.cy) / cam.fy * z, z], axis=1)
        xyz[m] = (pc - cam.t) @ cam.R
    rgb = rng.uniform(0, 1, (n_points, 3))
    return xyz.astype(np.float32), rgb.astype(np.float32)


def sfm_settings(dataset):
    if os.environ.get("SPLATAUDIT_SFM") == "smoke":
        return dict(SMOKE_SFM)
    return {**FSGS_SFM, "max_num_features": 16384} if dataset == "mip360" else dict(FSGS_SFM)


def sparse_sfm_init(scene, train_ids):
    """Colmap points triangulated from the train views, dataset poses held fixed."""
    with tempfile.TemporaryDirectory(prefix="splataudit_sfm_") as tmp:
        rec = triangulate(scene, train_ids, Path(tmp), sfm_settings(scene.dataset))
        pts = list(rec.points3D.values())
        xyz = np.array([p.xyz for p in pts], dtype=np.float32).reshape(-1, 3)
        rgb = np.array([p.color for p in pts], dtype=np.float32).reshape(-1, 3) / 255
    if len(xyz) == 0:
        raise RuntimeError("triangulation produced no points")
    return xyz, rgb


def dense_mvs_init(scene, train_ids):
    """Fsgs's dense init: patch-match stereo + fusion on top of the triangulation."""
    import pycolmap

    if not pycolmap.has_cuda:
        raise NotImplementedError("dense_mvs needs a cuda build of colmap (patch_match_stereo)")
    with tempfile.TemporaryDirectory(prefix="splataudit_mvs_") as tmp:
        tmp = Path(tmp)
        rec = triangulate(scene, train_ids, tmp, sfm_settings(scene.dataset))
        rec.write(str(tmp / "triangulated"))
        dense = tmp / "dense"
        pycolmap.undistort_images(str(dense), str(tmp / "triangulated"), str(tmp / "images"))
        pycolmap.patch_match_stereo(str(dense))
        pycolmap.stereo_fusion(str(dense / "fused.ply"), str(dense))
        return read_fused_ply(dense / "fused.ply")


_VGGT_CACHE = {}


def foundation_init(scene, train_ids, max_points=100_000, conf_quantile=0.5):
    """Vggt pointmaps on the train views, moved into the dataset frame by a sim(3) on the cameras."""
    import torch

    load_and_preprocess_images, pose_encoding_to_extri_intri = vggt_utils()

    cams = [scene.get_camera(i) for i in train_ids]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
    model = vggt_model(device)
    images = load_and_preprocess_images([str(c.image_path) for c in cams]).to(device)
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    half = torch.bfloat16 if use_bf16 else torch.float16
    try:
        with torch.no_grad(), torch.autocast(device_type=device, dtype=half):
            pred = model(images)
    except torch.cuda.OutOfMemoryError:
        _VGGT_CACHE.clear()
        torch.cuda.empty_cache()
        device = "cpu"
        images = images.cpu()
        with torch.no_grad():
            pred = vggt_model(device)(images)

    extr, _ = pose_encoding_to_extri_intri(pred["pose_enc"].float(), images.shape[-2:])
    extr = extr[0].cpu().numpy()
    pts = pred["world_points"][0].float().cpu().numpy().reshape(-1, 3)
    conf = pred["world_points_conf"][0].float().cpu().numpy().reshape(-1)
    rgb = images.permute(0, 2, 3, 1).float().cpu().numpy().reshape(-1, 3)
    del pred, images
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    s, R, T = align_sim3([(e[:3, :3], e[:3, 3]) for e in extr], [(c.R, c.t) for c in cams])
    xyz = s * (pts @ R.T) + T

    keep = conf >= np.quantile(conf, conf_quantile)
    xyz, rgb = xyz[keep], rgb[keep]
    assert len(xyz), "vggt returned no confident points"
    if len(xyz) > max_points:
        idx = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
    return xyz.astype(np.float32), rgb.clip(0, 1).astype(np.float32)


def vggt_utils():
    """(load_and_preprocess_images, pose_encoding_to_extri_intri), raising if vggt is absent."""
    try:
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    except ImportError:
        raise NotImplementedError(
            "vggt inits need vggt: pip install git+https://github.com/facebookresearch/vggt"
        ) from None
    return load_and_preprocess_images, pose_encoding_to_extri_intri


def vggt_model(device):
    """Vggt-1b with the heads we never read dropped, cached per device."""
    try:
        from vggt.models.vggt import VGGT
    except ImportError:
        raise NotImplementedError(
            "vggt inits need vggt: pip install git+https://github.com/facebookresearch/vggt"
        ) from None

    if device not in _VGGT_CACHE:
        m = VGGT.from_pretrained(VGGT_MODEL).to(device).eval()
        m.depth_head = None
        m.track_head = None
        if getattr(m, "point_head", None) is not None and hasattr(
            m.point_head, "frames_chunk_size"
        ):
            m.point_head.frames_chunk_size = 2
        _VGGT_CACHE[device] = m
    return _VGGT_CACHE[device]


def vggt_pointmap(scene, train_ids, order):
    """One vggt pass with the views fed in `order`, points put in the dataset frame.

    Returns xyz (S, H, W, 3), conf (S, H, W), rgb (S, H, W, 3), back in train_ids order.
    """
    import torch

    load_and_preprocess_images, pose_encoding_to_extri_intri = vggt_utils()
    cams = [scene.get_camera(i) for i in train_ids]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
    images = load_and_preprocess_images([str(cams[i].image_path) for i in order]).to(device)
    half = (
        torch.bfloat16
        if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )
    with torch.no_grad(), torch.autocast(device_type=device, dtype=half):
        pred = vggt_model(device)(images)

    extr, _ = pose_encoding_to_extri_intri(pred["pose_enc"].float(), images.shape[-2:])
    extr = extr[0].cpu().numpy()
    pts = pred["world_points"][0].float().cpu().numpy()
    conf = pred["world_points_conf"][0].float().cpu().numpy()
    rgb = images.permute(0, 2, 3, 1).float().cpu().numpy()
    del pred, images
    if device == "cuda":
        torch.cuda.empty_cache()

    # this pass has its own world frame, so align it before anything is compared across passes
    fed = [cams[i] for i in order]
    s, R, T = align_sim3([(e[:3, :3], e[:3, 3]) for e in extr], [(c.R, c.t) for c in fed])
    pts = s * (pts @ R.T) + T

    back = np.argsort(order)
    return pts[back], conf[back], rgb[back]


def permutation_spread(runs, scale):
    """How far each pixel's point wanders between passes, in units of the scene extent, (S, H, W)."""
    stack = np.stack(runs)
    mid = np.median(stack, axis=0)
    return np.median(np.linalg.norm(stack - mid, axis=-1), axis=0) / max(scale, 1e-8)


def sfm_agreement(scene, train_ids, xyz, sfm_xyz, scale, radius=16, tol=0.02):
    """Per-pixel depth agreement with the colmap points, 0.5 where colmap says nothing, (S, H, W)."""
    from scipy.spatial import cKDTree

    out = np.full(xyz.shape[:3], 0.5, dtype=np.float32)
    if not len(sfm_xyz):
        return out
    H, W = xyz.shape[1:3]
    for k, iid in enumerate(train_ids):
        cam = scene.get_camera(iid)
        pc = sfm_xyz @ cam.R.T + cam.t
        front = pc[:, 2] > 1e-6
        if not front.any():
            continue
        pc = pc[front]
        # vggt works on a square resize of the image, so put colmap's pixels on the same grid
        u = (cam.fx * pc[:, 0] / pc[:, 2] + cam.cx) * W / cam.width
        v = (cam.fy * pc[:, 1] / pc[:, 2] + cam.cy) * H / cam.height
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not inside.any():
            continue
        tree = cKDTree(np.stack([v[inside], u[inside]], axis=1))
        gv, gu = np.mgrid[0:H, 0:W]
        dist, idx = tree.query(np.stack([gv.ravel(), gu.ravel()], axis=1), k=1)
        near = dist <= radius

        cam_z = (xyz[k].reshape(-1, 3) @ cam.R.T + cam.t)[:, 2]
        delta = np.abs(cam_z - pc[inside][:, 2][idx])
        agree = np.exp(-delta / max(tol * scale, 1e-8))
        flat = out[k].reshape(-1)
        flat[near] = agree[near]
        out[k] = flat.reshape(H, W)
    return out


def rank01(x):
    """Values replaced by their rank, scaled to [0, 1]."""
    order = np.argsort(x, kind="stable")
    out = np.empty(len(x), dtype=np.float64)
    out[order] = np.linspace(0, 1, len(x))
    return out


def view_orders(n, k=6, seed=0):
    """Up to k distinct view orders: all of them when there are few views, random ones otherwise."""
    import itertools
    import math

    if math.factorial(n) <= k:
        return [tuple(o) for o in itertools.permutations(range(n))]
    rng = np.random.default_rng(seed)
    orders = [tuple(range(n))]
    while len(orders) < k:
        o = tuple(int(i) for i in rng.permutation(n))
        if o not in orders:
            orders.append(o)
    return orders


def sfm_points(scene, train_ids, cache=None, split_stem=None):
    """Colmap points for these views, read from the init cache when it already holds them."""
    if cache and split_stem:
        ply = init_path(cache, scene.dataset, scene.name, split_stem, "sparse_sfm", None)
        if ply.exists():
            return read_ply(ply)
    return sparse_sfm_init(scene, train_ids)


def cross_view_init(
    scene,
    train_ids,
    max_points=100_000,
    keep=0.5,
    weights=(1.0, 1.0, 1.0),
    include_sfm=True,
    passes=6,
    cache=None,
    split_stem=None,
):
    """Vggt points kept by confidence, stability across view orders and agreement with colmap."""
    orders = view_orders(len(train_ids), passes)
    runs = [vggt_pointmap(scene, train_ids, o) for o in orders]
    xyz = np.median(np.stack([r[0] for r in runs]), axis=0)
    conf = np.mean(np.stack([r[1] for r in runs]), axis=0)
    rgb = runs[0][2]

    scale = scene.camera_extent(train_ids)
    spread = permutation_spread([r[0] for r in runs], scale)

    sfm_xyz = np.zeros((0, 3), dtype=np.float32)
    if include_sfm:
        try:
            sfm_xyz, sfm_rgb = sfm_points(scene, train_ids, cache, split_stem)
        except Exception:
            sfm_rgb = np.zeros((0, 3), dtype=np.float32)
    agree = sfm_agreement(scene, train_ids, xyz, sfm_xyz, scale)

    wc, ws, wa = weights
    score = (
        wc * rank01(conf.reshape(-1))
        - ws * rank01(spread.reshape(-1))
        + wa * rank01(agree.reshape(-1))
    )
    pts, cols = xyz.reshape(-1, 3), rgb.reshape(-1, 3)
    take = score >= np.quantile(score, keep)
    pts, cols = pts[take], cols[take]
    assert len(pts), "every vggt point was scored out"
    if len(pts) > max_points:
        idx = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, cols = pts[idx], cols[idx]

    if include_sfm and len(sfm_xyz):
        pts = np.concatenate([pts, sfm_xyz])
        cols = np.concatenate([cols, sfm_rgb])
    return pts.astype(np.float32), cols.clip(0, 1).astype(np.float32)


def align_sim3(src, dst):
    """Sim(3) (s, R, T) with world_dst = s R world_src + T, fitted from matched (R, t) camera poses."""
    rot = sum(d[0].T @ s[0] for s, d in zip(src, dst, strict=True))
    u, _, vt = np.linalg.svd(rot)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    R = u @ vt
    cs = np.array([-r.T @ t for r, t in src])
    cd = np.array([-r.T @ t for r, t in dst])
    ds = np.linalg.norm(cs[:, None] - cs[None], axis=2)
    dd = np.linalg.norm(cd[:, None] - cd[None], axis=2)
    off = ds > 1e-12
    assert off.any(), "all source cameras share one centre, scale is unconstrained"
    s = float(dd[off].mean() / ds[off].mean())
    return s, R, (cd - s * (cs @ R.T)).mean(axis=0)


def triangulate(scene, train_ids, tmp, s):
    """Sift + exhaustive matching + point_triangulator with the dataset poses (fsgs recipe)."""
    import pycolmap

    cams = [scene.get_camera(i) for i in train_ids]
    img_dir = tmp / "images"
    img_dir.mkdir()
    for c in cams:
        os.symlink(c.sfm_image_path.resolve(), img_dir / c.name)
    db = tmp / "database.db"

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = cams[0].sfm_camera["model"]
    reader.camera_params = ",".join(f"{v:.10g}" for v in cams[0].sfm_camera["params"])
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = s["max_image_size"]
    ext.num_threads = s["num_threads"]
    ext.sift.max_num_features = s["max_num_features"]
    ext.sift.estimate_affine_shape = s["estimate_affine_shape"]
    ext.sift.domain_size_pooling = s["domain_size_pooling"]
    pycolmap.extract_features(
        db,
        img_dir,
        image_names=[c.name for c in cams],
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=ext,
    )

    match = pycolmap.FeatureMatchingOptions()
    match.guided_matching = s["guided_matching"]
    match.max_num_matches = s["max_num_matches"]
    match.num_threads = s["num_threads"]
    pycolmap.match_exhaustive(db, matching_options=match)

    database = pycolmap.Database.open(db)
    rec = pycolmap.Reconstruction()
    for cam in database.read_all_cameras():
        rec.add_camera_with_trivial_rig(cam)
    for im in database.read_all_images():
        c = scene.by_name(im.name)
        rec.add_image_with_trivial_frame(
            pycolmap.Image(name=im.name, camera_id=im.camera_id, image_id=im.image_id),
            pycolmap.Rigid3d(pycolmap.Rotation3d(c.R), c.t),
        )
    database.close()

    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_local_max_num_iterations = s["ba_local_max_num_iterations"]
    opts.ba_local_max_refinements = s["ba_local_max_refinements"]
    opts.ba_global_max_num_iterations = s["ba_global_max_num_iterations"]
    (tmp / "triangulated").mkdir()
    return pycolmap.triangulate_points(rec, db, img_dir, tmp / "triangulated", options=opts)


PLY_DTYPE = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
)


def write_ply(path, xyz, rgb):
    """Binary ply, xyz float32 + rgb uint8 (rgb given in [0, 1])."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.empty(len(xyz), dtype=PLY_DTYPE)
    data["x"], data["y"], data["z"] = np.asarray(xyz, np.float32).T
    data["red"], data["green"], data["blue"] = np.clip(np.round(np.asarray(rgb) * 255), 0, 255).T
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    tmp = path.with_name(f".tmp_{os.getpid()}_{path.name}")
    tmp.write_bytes(header.encode("ascii") + data.tobytes())
    os.replace(tmp, path)


def read_ply(path):
    """Ply from write_ply -> (xyz float32, rgb float32 in [0, 1])."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    n = int(
        next(
            line.split()[-1]
            for line in raw[:end].decode().splitlines()
            if line.startswith("element vertex")
        )
    )
    d = np.frombuffer(raw[end:], dtype=PLY_DTYPE, count=n)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float32)
    rgb = np.stack([d["red"], d["green"], d["blue"]], axis=1).astype(np.float32) / 255
    return xyz, rgb


def read_fused_ply(path):
    """Colmap's fused.ply (x y z nx ny nz r g b) -> (xyz, rgb in [0, 1])."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    n = int(
        next(
            line.split()[-1]
            for line in raw[:end].decode().splitlines()
            if line.startswith("element vertex")
        )
    )
    dt = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
            ("r", "u1"),
            ("g", "u1"),
            ("b", "u1"),
        ]
    )
    d = np.frombuffer(raw[end:], dtype=dt, count=n)
    return (
        np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float32),
        np.stack([d["r"], d["g"], d["b"]], 1).astype(np.float32) / 255,
    )
