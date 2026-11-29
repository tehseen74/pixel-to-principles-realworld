"""Video delivery: browser-compatible H.264, caching, missing/corrupt input, paths independent of the working directory."""
import shutil
from pathlib import Path

import pytest

from src import synth, video as V

ROOT = Path(__file__).resolve().parent.parent
needs_ffmpeg = pytest.mark.skipif(V.ffmpeg_exe() is None, reason="ffmpeg not available") \
    if hasattr(pytest.mark, "skipif") else (lambda f: f)


def _bundled():
    return sorted((ROOT / "data" / "synthetic").glob("*.mp4"))


def test_bundled_videos_exist_and_are_browser_playable():
    vids = _bundled()
    assert len(vids) == 12, "all 12 bundled synthetic videos must ship with the project"
    if V.ffmpeg_exe() is None:
        pytest.importorskip("imageio_ffmpeg")
    for v in vids:
        info = V.probe_codec(v)
        assert info["codec"] == "h264" and info["pix_fmt"] == "yuv420p", f"{v.name}: {info}"
        assert V.is_browser_playable(v), v.name


def test_manifest_video_paths_resolve_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                                  # cwd is not the project directory
    man = synth.load_metadata(ROOT / "data" / "metadata" / "manifest.json")
    assert len(man) == 12
    for m in man:
        assert Path(m["video"]).is_absolute() and Path(m["video"]).exists(), m["video"]


def test_generated_videos_are_h264(tmp_path):
    if V.ffmpeg_exe() is None:
        pytest.importorskip("imageio_ffmpeg")
    synth.generate(out=tmp_path / "synthetic", n=2, seed=0)
    for p in (tmp_path / "synthetic").glob("*.mp4"):
        assert V.probe_codec(p)["codec"] == "h264", p.name
    assert not list((tmp_path / "synthetic").glob("*raw_mp4v*")), "temporary mp4v files must be cleaned up"


def test_mpeg4_part2_is_converted_once_and_cached(tmp_path):
    """The original failure: OpenCV mp4v files are not playable in browsers."""
    import cv2
    import numpy as np
    raw = tmp_path / "legacy.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(10):
        vw.write(np.full((48, 64, 3), i * 20, np.uint8))
    vw.release()
    assert V.probe_codec(raw)["codec"] == "mpeg4" and not V.is_browser_playable(raw)
    out = V.playable_path(raw, tmp_path / "cache")
    assert out != raw and V.is_browser_playable(out) and out.parent.name == "video_cache"
    mtime = out.stat().st_mtime_ns
    assert V.playable_path(raw, tmp_path / "cache") == out and out.stat().st_mtime_ns == mtime   # cached, not redone


def test_h264_file_is_served_as_is(tmp_path):
    v = _bundled()[0]
    assert V.playable_path(v, tmp_path) == v
    assert not (tmp_path / "video_cache").exists()


def test_odd_dimensions_are_padded_to_even(tmp_path):
    import cv2
    import numpy as np
    raw = tmp_path / "odd.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25, (65, 47))
    for i in range(6):
        vw.write(np.full((47, 65, 3), 90, np.uint8))
    vw.release()
    info = V.probe_codec(V.playable_path(raw, tmp_path / "c"))
    assert info["width"] % 2 == 0 and info["height"] % 2 == 0


def test_missing_empty_and_corrupt_videos_raise_informative_errors(tmp_path):
    with pytest.raises(V.VideoError, match="not found"):
        V.playable_path(tmp_path / "nope.mp4", tmp_path)
    empty = tmp_path / "empty.mp4"; empty.write_bytes(b"")
    with pytest.raises(V.VideoError, match="empty"):
        V.playable_path(empty, tmp_path)
    bad = tmp_path / "bad.mp4"; bad.write_bytes(b"this is not a video" * 50)
    with pytest.raises(V.VideoError) as ei:
        V.playable_path(bad, tmp_path)
    assert "bad.mp4" in str(ei.value)


def test_library_video_survives_copy_and_move(tmp_path):
    """Videos stored in the library stay resolvable when the workspace directory is moved."""
    from src import workflow as W
    from helpers import analytic_tracks
    lib = W.Library(tmp_path / "ws")
    tr = next(iter(analytic_tracks(1).values()))
    eid = lib.save_experiment("clip", tr, video_path=_bundled()[0])
    assert lib.video_path(eid).exists()
    shutil.move(str(tmp_path / "ws"), str(tmp_path / "moved"))
    assert W.Library(tmp_path / "moved").video_path(eid).exists()
    (tmp_path / "moved" / "experiments" / eid / "video.mp4").unlink()
    assert W.Library(tmp_path / "moved").video_path(eid) is None          # missing file reported, not raised
