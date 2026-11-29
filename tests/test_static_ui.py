"""Static checks of app.py / ui/*.py that need neither Streamlit nor a browser."""
import ast
import builtins
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [ROOT / "app.py"] + sorted((ROOT / "ui").glob("*.py")) + sorted((ROOT / "src").glob("*.py"))


def _undefined(tree):
    defined = set(dir(builtins)) | {"__file__", "__name__"}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(n.name)
        elif isinstance(n, ast.arg):
            defined.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            defined.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                defined.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            defined.add(n.name)
    return sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                   and n.id not in defined})


def test_no_undefined_names_in_app_ui_and_src():
    bad = {f.name: u for f in FILES if (u := _undefined(ast.parse(f.read_text(encoding="utf-8"))))}
    assert not bad, bad


def test_no_machine_specific_absolute_paths():
    for f in FILES:
        text = f.read_text(encoding="utf-8")
        for needle in ("/content/", "/Users/", "C:\\\\", "/home/", "/mnt/"):
            assert needle not in text, f"{f.name} hard-codes {needle!r}"


def test_every_page_is_wired_into_navigation():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for page in ("home", "lab", "motion", "discovery_page", "validation", "library", "methodology"):
        assert f"{page}.render" in app and callable(getattr(__import__(f"ui.{page}", fromlist=["render"]), "render", None))


def test_streamlit_config_is_safe_for_public_deployment():
    import pytest
    tomllib = pytest.importorskip("tomllib")
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    assert cfg["server"]["headless"] is True
    assert cfg["server"].get("enableCORS", True) is True and cfg["server"].get("enableXsrfProtection", True) is True
