import hashlib, json
from pathlib import Path
import numpy as np
import pytest
from src import synth, vision

MAIN_GT = Path(__file__).resolve().parent.parent / "data" / "metadata" / synth.GT_NAME


def _h(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def test_multiple_experiments(tmp_path):
    m = synth.generate(out=tmp_path, n=6, seed=1)
    assert len(m) == 6
    assert [x["kind"] for x in m] == ["free_fall"] * 3 + ["projectile"] * 3
    assert len({x["id"] for x in m}) == 6
    for x in m:
        assert Path(x["video"]).exists() and x["n_frames"] >= 8 and x["g"] == synth.G


def test_test_generation_never_touches_main_metadata(tmp_path, monkeypatch):
    before = _h(MAIN_GT)
    monkeypatch.chdir(tmp_path)                              # cwd-relative writes must not leak either
    synth.generate(out=tmp_path / "vids", n=2, seed=0)
    synth.generate(out="rel_out", n=2, seed=0)
    assert _h(MAIN_GT) == before
    assert not (tmp_path / "data").exists()                  # old code created ./data/metadata in cwd


def test_metadata_written_next_to_non_project_output(tmp_path):
    synth.generate(out=tmp_path / "scratch", n=2, seed=0)
    assert (tmp_path / "scratch" / synth.GT_NAME).exists()


def test_project_layout_uses_sibling_metadata_dir(tmp_path):
    synth.generate(out=tmp_path / "data" / "synthetic", n=2, seed=0)
    assert (tmp_path / "data" / "metadata" / synth.GT_NAME).exists()
    assert (tmp_path / "data" / "metadata" / synth.MANIFEST_NAME).exists()


def test_explicit_metadata_path(tmp_path):
    gt = tmp_path / "elsewhere" / "gt.json"
    synth.generate(out=tmp_path / "v", n=2, seed=0, metadata_path=gt)
    assert gt.exists() and (gt.parent / synth.MANIFEST_NAME).exists()


def test_relative_and_absolute_paths_equivalent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = synth.generate(out="rel", n=2, seed=4)
    b = synth.generate(out=tmp_path / "abs", n=2, seed=4)
    assert Path(a[0]["video"]).exists() and Path(b[0]["video"]).exists()
    ta, tb = vision.track(a[0]["video"]), vision.track(b[0]["video"])
    assert np.allclose(ta, tb)
    loaded = synth.load_metadata(tmp_path / "rel" / synth.GT_NAME)
    assert all(Path(x["video"]).is_absolute() and Path(x["video"]).exists() for x in loaded)


def test_stored_paths_are_portable_not_absolute(tmp_path):
    synth.generate(out=tmp_path, n=2, seed=0)
    raw = json.load(open(tmp_path / synth.GT_NAME))
    assert all(not Path(x["video"]).is_absolute() for x in raw)
    assert "pytest" not in json.dumps(raw)


def test_manifest_contains_no_ground_truth(tmp_path):
    synth.generate(out=tmp_path, n=4, seed=0)
    man = json.load(open(tmp_path / synth.MANIFEST_NAME))
    forbidden = {"x0", "y0", "vx", "vy", "g", "kind", "noise_px", "n_frames"}
    assert all(not (forbidden & set(e)) for e in man)
    assert (tmp_path / synth.GT_NAME).name.endswith("EVALUATION_ONLY.json")


def test_metadata_matches_returned_values(tmp_path):
    m = synth.generate(out=tmp_path, n=3, seed=2)
    loaded = synth.load_metadata(tmp_path / synth.GT_NAME)
    for a, b in zip(m, loaded):
        assert a["id"] == b["id"] and a["y0"] == b["y0"] and a["vy"] == b["vy"]


def test_reproducible_generation(tmp_path):
    a = synth.generate(out=tmp_path / "a", n=4, seed=7)
    b = synth.generate(out=tmp_path / "b", n=4, seed=7)
    c = synth.generate(out=tmp_path / "c", n=4, seed=8)
    strip = lambda ms: [{k: v for k, v in x.items() if k != "video"} for x in ms]
    assert strip(a) == strip(b) and strip(a) != strip(c)
    for x, y in zip(a, b):
        assert np.array_equal(vision.track(x["video"]), vision.track(y["video"]))


def test_noise_level_parameter(tmp_path):
    m = synth.generate(out=tmp_path, n=4, seed=0, noise_levels=(0.0,))
    assert all(x["noise_px"] == 0.0 for x in m)
    m2 = synth.generate(out=tmp_path / "n", n=4, seed=0, noise_levels=(2.0,))
    assert all(x["noise_px"] == 2.0 for x in m2)
    with pytest.raises(ValueError):
        synth.generate(out=tmp_path / "bad", n=2, noise_levels=(-1.0,))
    with pytest.raises(ValueError):
        synth.generate(out=tmp_path / "bad2", n=0)


def test_noise_increases_tracking_scatter(tmp_path):
    def scatter(level):
        res = []
        for x in synth.generate(out=tmp_path / f"n{level}", n=6, seed=5, noise_levels=(level,)):
            tr = vision.track(x["video"])
            if x["kind"] != "projectile":
                continue
            c = np.polyfit(tr[:, 0], tr[:, 2], 2)
            res.append(np.std(tr[:, 2] - np.polyval(c, tr[:, 0])))
        return np.mean(res)
    s0, s1, s3 = scatter(0.0), scatter(1.0), scatter(3.0)
    assert s0 < s1 < s3
    assert s3 < 0.2                     # 3 px of noise is ~0.075 m; tracker must not blow up
