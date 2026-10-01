from pathlib import Path
import subprocess
import sys


def test_3d_bundle_projection_and_picking():
    root = Path(__file__).resolve().parents[1]
    for command in [
        [sys.executable, 'scripts/bundle_seafarers_web.py', '--check'],
        ['node', '--check', 'src/catan_engine/seafarers_web/app.js'],
        ['node', 'tests/js/seafarers_board3d.test.js'],
    ]:
        result = subprocess.run(command, cwd=root, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
