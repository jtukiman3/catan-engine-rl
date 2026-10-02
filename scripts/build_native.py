#!/usr/bin/env python3
"""Build the optional native engine for this Python interpreter (source checkout)."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "native/Cargo.toml"
    env = {**os.environ, "PYO3_PYTHON": sys.executable}
    subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path", str(manifest)],
                   env=env, check=True)
    name = "_catan_native.dll" if sys.platform == "win32" else "lib_catan_native.dylib" if sys.platform == "darwin" else "lib_catan_native.so"
    target = root / "src/catan_engine" / ("_catan_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    shutil.copy2(root / "native/target/release" / name, target)
    print(target)


if __name__ == "__main__":
    main()
