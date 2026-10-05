from pathlib import Path
import subprocess


def test_seafarers_web_session_regressions() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["node", "tests/js/seafarers_web_session.test.js"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_normal_artwork_layout_regressions() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["node", "tests/js/seafarers_art_layout.test.js"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_hd_artwork_atlas() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["node", "tests/js/seafarers_hd_art.test.js"],
        cwd=root, check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
