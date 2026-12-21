#!/usr/bin/env python3
"""Install built wheels into clean environments and verify backend behavior."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
SMOKE = r"""
import sys
import numpy as np
import infomeasure as im
from infomeasure.backends.native import load_native
from infomeasure.utils.exceptions import BackendUnavailableError

expected = sys.argv[1]
non_source = sys.argv[2]
assert non_source not in im.__file__, im.__file__

native = load_native()
assert (native is not None) == (expected == "rust")

data = np.array([1, 2, 1, 3, 1], dtype=np.int64)
with im.backend("python"):
    python = im.estimator(data, measure="h", approach="discrete")
    assert python.backend_used is None
    py_global = python.global_val()
    py_local = python.local_vals()
    assert python.backend_used == "python"

with im.backend("auto"):
    auto = im.estimator(data, measure="h", approach="discrete")
    assert np.allclose(auto.global_val(), py_global)
    assert np.allclose(auto.local_vals(), py_local)
    assert auto.backend_used == expected

if expected == "rust":
    with im.backend("rust"):
        rust = im.estimator(data, measure="h", approach="discrete")
        assert np.allclose(rust.global_val(), py_global)
        assert np.allclose(rust.local_vals(), py_local)
        assert rust.backend_used == "rust"
else:
    with im.backend("rust"):
        try:
            im.entropy(data, approach="discrete")
        except BackendUnavailableError:
            pass
        else:
            raise AssertionError("forced Rust unexpectedly succeeded without extension")
print(im.__file__, expected)
"""


def run(command, *, cwd, env):
    subprocess.run(command, cwd=cwd, env=env, check=True)


def verify_wheel(wheel, backend, args, env):
    with tempfile.TemporaryDirectory(prefix=f"im-{backend}-") as tmp:
        tmp = Path(tmp)
        environment = tmp / "env"
        work = tmp / "work"
        work.mkdir()
        run(
            ["uv", "venv", "--quiet", "--python", args.python, str(environment)],
            cwd=work,
            env=env,
        )
        python = environment / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        install = ["uv", "pip", "install", "--quiet", "--python", str(python)]
        if args.offline:
            install.append("--offline")
        install.append(str(wheel))
        if args.integration and backend == "native":
            install.append("pytest")
        run(install, cwd=work, env=env)
        run(
            [str(python), "-c", SMOKE, backend, str(Path.cwd())],
            cwd=work,
            env=env,
        )
        if args.integration and backend == "native":
            tests = tmp / "tests"
            tests.mkdir()
            shutil.copy(REPOSITORY / "tests" / "conftest.py", tests / "conftest.py")
            shutil.copytree(REPOSITORY / "tests" / "backends", tests / "backends")
            run([str(python), "-m", "pytest", "-q", "tests"], cwd=tmp, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pure", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument(
        "--python", default=f"{sys.version_info.major}.{sys.version_info.minor}"
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--integration", action="store_true")
    args = parser.parse_args()

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    if args.offline:
        env["UV_OFFLINE"] = "1"

    verify_wheel(args.pure.resolve(), "python", args, env)
    verify_wheel(args.native.resolve(), "rust", args, env)


if __name__ == "__main__":
    main()
