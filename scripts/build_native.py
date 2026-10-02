#!/usr/bin/env python3
"""Build the optional native engine for this Python interpreter (source checkout)."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "native/Cargo.toml"
    env = {**os.environ, "PYO3_PYTHON": sys.executable}
    subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path", str(manifest)],
                   env=env, check=True)
    name = "_catan_native.dll" if sys.platform == "win32" else "lib_catan_native.dylib" if sys.platform == "darwin" else "lib_catan_native.so"
    target = root / "src/catan_engine" / ("_catan_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    # Replace the inode atomically: truncating an imported shared library can
    # crash a running server or test process that still has it mapped.
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".native-build-", delete=False) as staged:
        staged_path = Path(staged.name)
    try:
        shutil.copy2(root / "native/target/release" / name, staged_path)
        os.replace(staged_path, target)
    finally:
        staged_path.unlink(missing_ok=True)
    print(target)


if __name__ == "__main__":
    main()
