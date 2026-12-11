"""Load individual upstream CPU oracles without importing their worker packages."""
import importlib.util
import os
from pathlib import Path
import sys


def upstream(name):
    root = Path(os.environ.get("ACE_REF", Path.home() / "Worktrees/ace-music-ref"))
    path = root / "acemusic" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # The read-only upstream worktree must not receive Python cache files.
    exec(compile(path.read_bytes(), path, "exec"), module.__dict__)
    return module
