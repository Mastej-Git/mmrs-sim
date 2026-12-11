"""Re-export the stock crossroads and synthetic three-circle regression fixtures.

All three exports use the simulator in this checkout. The synthetic input is
kept separate from the scaled TurtleBot 4 production scenario.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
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
        for fixture in ("Crossroads8.lean", "CirclesExport.lean", "ThreeCirclesPermits.lean"):
            if (out / fixture).read_bytes() != (lean / fixture).read_bytes():
                raise SystemExit(f"{fixture} differs from the simulator export")
            print(f"{fixture} matches")


if __name__ == "__main__":
    main()
