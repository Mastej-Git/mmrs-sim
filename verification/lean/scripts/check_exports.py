"""Re-export the stock crossroads and synthetic three-circle regression fixtures.

All three exports use the simulator in this checkout. The synthetic input is
kept separate from the scaled TurtleBot 4 production scenario.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


GENERATED = ("Crossroads8.lean", "CirclesExport.lean", "ThreeCirclesPermits.lean")


def build_regenerated(lean, out, env):
    """Build fresh exports and manuscript bounds without local checkout object files."""
    for config in ("lean-toolchain", "lakefile.toml", "lake-manifest.json"):
        shutil.copyfile(lean / config, out / config)
    for src in lean.glob("*.lean"):
        if src.name not in GENERATED:
            shutil.copyfile(src, out / src.name)
    kernel_env = env.copy()
    kernel_env.pop("LEAN_PATH", None)
    subprocess.run(["lake", "build", "MMRS"], cwd=out, env=kernel_env, check=True)
    print("Kernel replay passed on the three fresh exports and the six manuscript margins.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-replay", action="store_true",
                        help="report byte differences and kernel-check the newly generated modules")
    args = parser.parse_args()
    lean = Path(__file__).resolve().parents[1]
    repo = lean.parents[1]
    scripts = lean / "scripts"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        env = dict(os.environ, PYTHONPATH=str(repo), PYTHONHASHSEED="0", MPLBACKEND="Agg",
                   MPLCONFIGDIR=str(out / "matplotlib"), OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, scripts / "test_exports.py"], cwd=repo, env=env, check=True)
        subprocess.run([sys.executable, scripts / "audit_net.py", "--export-8r", out / "Crossroads8.lean"],
                       cwd=repo, env=env, check=True)
        for script, fixture in [("export_case.py", "CirclesExport.lean"),
                                ("export_permits.py", "ThreeCirclesPermits.lean")]:
            with (out / fixture).open("w") as stream:
                subprocess.run([sys.executable, scripts / script], cwd=repo, env=env, stdout=stream, check=True)
        for fixture in GENERATED:
            same = (out / fixture).read_bytes() == (lean / fixture).read_bytes()
            print(f"{fixture}: {'byte-identical' if same else 'byte difference'}", flush=True)
            if not same and not args.kernel_replay:
                raise SystemExit(f"{fixture} differs from the simulator export")
        if args.kernel_replay:
            build_regenerated(lean, out, env)


if __name__ == "__main__":
    main()
