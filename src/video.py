"""Browser-compatible video delivery.

Why this module exists
----------------------
OpenCV's ``mp4v`` writer produces MPEG-4 Part 2 video inside an MP4 container. Desktop players
decode it, but browsers (Chrome, Firefox, Safari, and therefore Streamlit's ``st.video``) do not: the player shows a blank box. Browsers need H.264 (AVC), yuv420p, with the
``moov`` atom at the start of the file.

``playable_path`` returns a path to a browser-playable copy of any video, transcoding with ffmpeg
when needed and caching the result (keyed by content hash), so a video is converted at most once.

ffmpeg is located via the system ``ffmpeg`` binary or, failing that, the ``imageio-ffmpeg`` pip
package (which bundles a static binary), so no apt packages are required on Streamlit Community Cloud.

No Streamlit import here: this module is UI-independent and unit-testable.
"""
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

BROWSER_CODECS = {"h264", "vp8", "vp9", "av1"}
H264_ONLY_CONTAINERS = {".mp4", ".m4v", ".mov"}
_CACHE_NAME = "video_cache"


class VideoError(RuntimeError):
    """Video missing, unreadable, or could not be converted. Message names the file and the cause."""


def ffmpeg_exe():
    """Path to an ffmpeg binary, or None if neither the system nor imageio-ffmpeg provides one."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                                              # noqa: BLE001 - optional dependency
        return None


def probe_codec(path):
    """Return ``dict(codec, pix_fmt, width, height)`` from ``ffmpeg -i`` stderr (no ffprobe needed).

    Raises VideoError if the file is missing or ffmpeg is unavailable / cannot parse it.
    """
    p = Path(path)
    if not p.exists():
        raise VideoError(f"Video file not found: {p}")
    exe = ffmpeg_exe()
    if exe is None:
        raise VideoError("ffmpeg is not available (install the 'imageio-ffmpeg' package).")
    r = subprocess.run([exe, "-hide_banner", "-i", str(p)], capture_output=True, text=True, timeout=60)
    line = next((ln for ln in r.stderr.splitlines() if "Video:" in ln), None)
    if line is None:
        raise VideoError(f"No video stream found in {p.name}.")
    codec = re.search(r"Video:\s*([A-Za-z0-9_]+)", line).group(1).lower()
    fields = [f.strip() for f in re.sub(r"\([^)]*\)", "", line.split("Video:", 1)[1]).split(",")]
    pix = next((f.split()[0].lower() for f in fields[1:] if re.fullmatch(r"[a-z]+[0-9]+[a-z0-9]*", f.split()[0].lower())
                if f), "")
    size = re.search(r"(\d{2,5})x(\d{2,5})", " ".join(fields[1:]))
    if size is None:
        raise VideoError(f"Could not determine frame size of {p.name}.")
    return dict(codec=codec, pix_fmt=pix, width=int(size.group(1)), height=int(size.group(2)))


def is_browser_playable(path):
    """True if the file is already H.264/yuv420p in an MP4-family container (or WebM VP8/VP9/AV1)."""
    p = Path(path)
    info = probe_codec(p)
    if p.suffix.lower() in H264_ONLY_CONTAINERS:
        return info["codec"] == "h264" and info["pix_fmt"] in ("yuv420p", "yuvj420p")
    if p.suffix.lower() == ".webm":
        return info["codec"] in {"vp8", "vp9", "av1"}
    return False


def _file_key(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def transcode_h264(src, dst, crf=14):
    """Transcode ``src`` to H.264/yuv420p MP4 at ``dst`` (even dimensions, faststart). Atomic write."""
    src, dst = Path(src), Path(dst)
    exe = ffmpeg_exe()
    if exe is None:
        raise VideoError(f"Cannot convert {src.name} to H.264: ffmpeg is not available. "
                         "Install it with `pip install imageio-ffmpeg`.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".mp4", dir=dst.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(tmp)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
            raise VideoError(f"ffmpeg failed to convert {src.name} to H.264: {r.stderr.strip()[-300:]}")
        tmp.replace(dst)
    except subprocess.TimeoutExpired as e:
        raise VideoError(f"Converting {src.name} to H.264 timed out.") from e
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def playable_path(path, cache_dir):
    """Return a path to a browser-playable version of ``path`` (the file itself if already playable).

    Converted copies live in ``<cache_dir>/video_cache/<content-hash>.mp4`` and are reused.
    Raises VideoError with an explicit message if the file is missing or cannot be converted.
    """
    p = Path(path)
    if not p.exists():
        raise VideoError(f"Video file not found: {p}")
    if p.stat().st_size == 0:
        raise VideoError(f"Video file is empty: {p}")
    if is_browser_playable(p):
        return p
    out = Path(cache_dir) / _CACHE_NAME / f"{_file_key(p)}.mp4"
    if out.exists() and out.stat().st_size > 0:
        return out
    return transcode_h264(p, out)
