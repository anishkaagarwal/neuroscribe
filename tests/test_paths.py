"""
Tests for paths.py (shared path resolution).

Run from the repo root:  python tests/test_paths.py
Exits non-zero if any check fails, so CI catches regressions.

Nothing is written inside the repo: every case points paths.py at a
temporary directory, and the environment is restored afterwards.
"""

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Make the project root importable when run as tests/test_paths.py
sys.path.insert(0, str(REPO_ROOT))

import paths  # noqa: E402

ENV_VAR = "NEUROSCRIBE_RECORDINGS_DIR"


@contextmanager
def sandbox(override=None):
    """Temp dir as PROJECT_ROOT and cwd, with ENV_VAR set to `override` (None = unset).

    `override` may be a callable taking the temp dir, for values built from it.
    """
    saved_env = os.environ.get(ENV_VAR)
    saved_root = paths.PROJECT_ROOT
    saved_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        try:
            paths.PROJECT_ROOT = tmp
            os.chdir(tmp)
            value = override(tmp) if callable(override) else override
            if value is None:
                os.environ.pop(ENV_VAR, None)
            else:
                os.environ[ENV_VAR] = str(value)
            yield tmp
        finally:
            # Leave the temp dir before it is deleted (Windows cannot remove the cwd).
            os.chdir(saved_cwd)
            paths.PROJECT_ROOT = saved_root
            if saved_env is None:
                os.environ.pop(ENV_VAR, None)
            else:
                os.environ[ENV_VAR] = saved_env


def test_project_root_is_repo_root():
    assert isinstance(paths.PROJECT_ROOT, Path)
    assert paths.PROJECT_ROOT.is_absolute(), paths.PROJECT_ROOT
    assert paths.PROJECT_ROOT == REPO_ROOT, (paths.PROJECT_ROOT, REPO_ROOT)
    assert (paths.PROJECT_ROOT / "paths.py").is_file()


def test_default_is_recordings_under_project_root():
    with sandbox() as tmp:
        result = paths.recordings_dir()
        assert isinstance(result, Path)
        assert result == tmp / "recordings", result
        assert result.is_dir(), "default recordings dir was not created"


def test_empty_override_falls_back_to_default():
    with sandbox(override="") as tmp:
        assert paths.recordings_dir() == tmp / "recordings"


def test_override_is_used_and_parents_are_created():
    with sandbox(override=lambda tmp: tmp / "a" / "b" / "recs") as tmp:
        result = paths.recordings_dir()
        assert result == tmp / "a" / "b" / "recs", result
        assert result.is_dir(), "nested override dir was not created"
        assert not (tmp / "recordings").exists(), "default dir created despite override"


def test_existing_dir_is_reused_and_contents_kept():
    with sandbox() as tmp:
        first = paths.recordings_dir()
        (first / "meeting.txt").write_text("transcript", encoding="utf-8")
        second = paths.recordings_dir()
        assert second == first
        assert (second / "meeting.txt").read_text(encoding="utf-8") == "transcript"


def test_override_with_spaces():
    # Typical Windows locations ("C:\Users\Some Name\My Recordings") contain spaces.
    with sandbox(override=lambda tmp: tmp / "My Recordings" / "Team Calls") as tmp:
        result = paths.recordings_dir()
        assert result == tmp / "My Recordings" / "Team Calls", result
        assert result.is_dir()


def test_relative_override_resolves_against_cwd():
    with sandbox(override="relative_recs") as tmp:
        result = paths.recordings_dir()
        assert result == Path("relative_recs"), result
        assert (tmp / "relative_recs").is_dir(), "relative override not created under cwd"


def test_windows_separators_and_drive():
    if os.name != "nt":
        return  # backslash is a separator only on Windows
    with sandbox() as tmp:
        assert tmp.drive, f"expected a drive letter or UNC share: {tmp}"
        target = tmp / "win" / "recs"

        # Backslashes, forward slashes and a mix must all name the same directory.
        back = str(target)
        forward = back.replace("\\", "/")
        mixed = str(tmp) + "/win\\recs"
        for raw in (back, forward, mixed, back + "\\"):
            os.environ[ENV_VAR] = raw
            result = paths.recordings_dir()
            assert result == target, f"{raw!r} resolved to {result}"
            assert result.is_dir()

        # Drive letters are case-insensitive.
        if len(tmp.drive) == 2:
            os.environ[ENV_VAR] = back[0].swapcase() + back[1:]
            assert paths.recordings_dir() == target


TESTS = [
    test_project_root_is_repo_root,
    test_default_is_recordings_under_project_root,
    test_empty_override_falls_back_to_default,
    test_override_is_used_and_parents_are_created,
    test_existing_dir_is_reused_and_contents_kept,
    test_override_with_spaces,
    test_relative_override_resolves_against_cwd,
    test_windows_separators_and_drive,
]


if __name__ == "__main__":
    for test in TESTS:
        test()
    print(f"All {len(TESTS)} path resolution checks passed.")
