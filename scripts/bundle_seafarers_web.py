"""Bundle shared art/3D code into app.js for compatibility with running servers.

Older Python processes do not serve newly added asset paths. Keep canonical
sources separately, while the live client needs only the existing app.js route.
"""
from pathlib import Path
import argparse

root = Path(__file__).resolve().parents[1] / 'src/catan_engine/seafarers_web'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--check', action='store_true')
args = parser.parse_args()
app = (root / 'app.js').read_text()
client = app[app.index('const $=id=>document.getElementById(id)'):]
bundled = ((root / 'art.js').read_text() + '\n'
           + (root / 'hd-art.js').read_text() + (root / 'board3d.js').read_text() + client)
if args.check:
    if app != bundled:
        raise SystemExit('Run python scripts/bundle_seafarers_web.py to sync shared browser code.')
else:
    (root / 'app.js').write_text(bundled)
