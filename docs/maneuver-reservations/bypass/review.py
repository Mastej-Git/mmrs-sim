"""Restore the published traces, replay their independent checks and optionally rerun the simulator."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
COMPANION = HERE.parent
MANIFEST = json.loads((HERE / "trace-digests.json").read_text())
ARCHIVE = HERE / "traces.tar.xz"
MEMBERS = ("live", "layouts", "tracking")


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def check_json(target, record):
    with gzip.open(target, "rb") as stream:
        if digest(stream) != record["json_sha256"]:
            raise ValueError(f"{target}: JSON differs from the publication")


def restore():
    with ARCHIVE.open("rb") as source:
        if digest(source) != MANIFEST["archive_sha256"]:
            raise ValueError(f"{ARCHIVE}: archive digest differs from the publication")
    records = MANIFEST["records"]
    missing = {name for name in MEMBERS if not (HERE / f"{name}.json.gz").exists()}
    if missing:
        with tarfile.open(ARCHIVE, "r|xz") as bundle:
            for member in bundle:
                name = member.name.removesuffix(".json")
                if not member.isfile() or member.name != name + ".json" or name not in MEMBERS:
                    raise ValueError(f"Unexpected member {member.name}")
                if name not in missing:
                    continue
                target = HERE / (member.name + ".gz")
                record = records[f"bypass/{target.name}"]
                with tempfile.NamedTemporaryFile(dir=HERE, delete=False) as tmp:
                    temp_path = Path(tmp.name)
                try:
                    with temp_path.open("wb") as output, bundle.extractfile(member) as original:
                        with gzip.GzipFile(filename="", mode="wb", fileobj=output,
                                           compresslevel=record["gzip_level"], mtime=0) as encoded:
                            for block in iter(lambda: original.read(1024 * 1024), b""):
                                encoded.write(block)
                    check_json(temp_path, record)
                    temp_path.replace(target)
                finally:
                    temp_path.unlink(missing_ok=True)
                missing.remove(name)
        if missing:
            raise ValueError(f"Missing trace members: {sorted(missing)}")
    for relative, record in records.items():
        check_json(COMPANION / relative, record)
    print(f"Verified the SHA-256 digests of {len(records)} trace files. Figure inputs are ready.", flush=True)


def audit(work):
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "bypass",
                    "-p", "test_*.py"], cwd=COMPANION, check=True)
    summaries = (
        ("bypass/verify.py", "bypass/verified.json"),
        ("bypass/verify_tracking.py", "bypass/verified-tracking.json"),
        ("bypass/verify_live.py", "bypass/verified-live.json"),
        ("bypass/verify_layouts.py", "bypass/verified-layouts.json"),
        ("evidence/maneuver_cover.py", "evidence/maneuver-cover.json"),
        ("bypass/feedback_cases_verify.py", "bypass/feedback_cases_verified.json"),
        ("bypass/feedback_braking_verify.py", "bypass/feedback_braking_verified.json"),
        ("bypass/feedback_pairs.py", "bypass/feedback_pairs_verified.json"),
    )
    for source, expected in summaries:
        observed = subprocess.check_output([sys.executable, "-B", source], cwd=COMPANION)
        if json.loads(observed) != json.loads((COMPANION / expected).read_bytes()):
            raise ValueError(f"{source}: result differs from {expected}")
        print(f"Verified {expected}", flush=True)
    for verifier, summary, name in (
        ("verify_dual_bypass.py", "verified-dual-bypass.json", "DualBypassOrders.lean"),
        ("verify_late_requests.py", "verified-late-requests.json", "LateRequestOrders.lean"),
        ("verify_recurring_requests.py", "verified-recurring-requests.json", "RecurringRequestOrders.lean"),
        ("verify_cutoff_requests.py", "verified-cutoff-requests.json", "CutoffRequestOrders.lean"),
        ("verify_guard_requests.py", "verified-guard-requests.json", "GuardRequestOrders.lean"),
        ("local_global_verify.py", "local_global_verified.json", "local_global_orders.lean"),
        ("revised_aisles_verify.py", "revised_aisles_verified.json", "RevisedAisleOrders.lean"),
    ):
        cert = work / name
        observed = subprocess.check_output(
            [sys.executable, "-B", HERE / verifier, "--lean", cert], cwd=COMPANION
        )
        if json.loads(observed) != json.loads((HERE / summary).read_bytes()):
            raise ValueError(f"{verifier}: result differs from {summary}")
        if cert.read_bytes() != (HERE / name).read_bytes():
            raise ValueError(f"{verifier}: regenerated {name} differs from the publication")
        print(f"Verified {summary} and regenerated {name}", flush=True)
    subprocess.run([sys.executable, "-B", "recovery/check_recovery.py"], cwd=COMPANION, check=True)
    for name, result in (("StoppedBypass", "trials"), ("LayoutOrders", "layouts")):
        path = work / f"{name}.lean"
        subprocess.run([sys.executable, "-B", HERE / "export_banker.py",
                        HERE / f"{result}.json.gz", path], check=True)
        if path.read_bytes() != (HERE / path.name).read_bytes():
            raise ValueError(f"Regenerated {name} differs from the publication")
    portable = work / "PublicBankerOrders.lean"
    subprocess.run([sys.executable, "-B", HERE / "export_public_banker.py", portable], check=True)
    if portable.read_bytes() != (HERE / portable.name).read_bytes():
        raise ValueError("The standalone Lean certificate differs from its export")



def regenerate(checkout, work, model, guard_checkout=None):
    # Each fresh process starts with the documented numeric and hash settings.
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg",
               MPLCONFIGDIR=str(work / "mpl"))
    commands = [
        ("bypass/trials", "bypass/experiment.py", [checkout, model]),
        ("bypass/live", "bypass/live_tracking.py", [checkout, model]),
        ("bypass/layouts", "bypass/layouts.py", [checkout, model]),
        ("bypass/dual_bypass", "bypass/dual_bypass.py", [checkout, model]),
        ("bypass/late_requests", "bypass/late_requests.py", [checkout, model]),
        ("bypass/recurring_requests", "bypass/recurring_requests.py", [checkout, model]),
        ("bypass/cutoff_requests", "bypass/cutoff_requests.py", [checkout, model]),
        ("bypass/tracking", "bypass/tracking.py", [checkout, "--source", work / "trials.json.gz"]),
        ("recovery/results", "recovery/partial_recovery.py", [checkout]),
    ]
    if guard_checkout:
        commands.extend([
            ("bypass/guard_requests", "bypass/guard_requests.py", [guard_checkout, model]),
            ("bypass/local_global", "bypass/local_global.py", [guard_checkout]),
            ("bypass/revised_aisles", "bypass/revised_aisles.py", [guard_checkout]),
            ("bypass/feedback_cases", "bypass/feedback_cases.py", [guard_checkout]),
            ("bypass/feedback_braking", "bypass/feedback_braking.py", [guard_checkout]),
        ])
    for stem, driver, positional in commands:
        suffix = ".jsonl.gz" if stem == "bypass/feedback_cases" else ".json.gz"
        fresh = work / (Path(stem).name + suffix)
        subprocess.run([sys.executable, "-B", driver, *positional, "--output", fresh],
                       cwd=COMPANION, env=env, check=True, stdout=subprocess.DEVNULL)
        public_measurement = driver in {"bypass/dual_bypass.py", "bypass/late_requests.py",
                                        "bypass/recurring_requests.py", "bypass/cutoff_requests.py",
                                        "bypass/guard_requests.py"}
        tagged = public_measurement or driver in {"bypass/experiment.py", "bypass/live_tracking.py",
                                                   "bypass/layouts.py"}
        record = MANIFEST["records"][stem + suffix]
        if tagged and (model == "paper") != public_measurement:
            # Compare every original byte except the identifier of the equivalent implementation.
            implementation = hashlib.sha256((HERE / "paper_controller.py").read_bytes()).hexdigest()
            revision = subprocess.check_output(["git", "-C", positional[0], "rev-parse", "HEAD"]).strip()
            prefix = b'{"simulator":"' + revision + b'","model":"'
            public = prefix + b"paper-reservation-reference@sha256:" + implementation.encode() + b'",'
            original = prefix + b'71ded634904e5ddcea87e9eb88cf037d886869df",'
            recorded, generated = (public, original) if public_measurement else (original, public)
            with gzip.open(fresh, "rb") as stream:
                if stream.read(len(generated)) != generated:
                    raise ValueError(f"{driver}: expected controller identifier missing")
                h = hashlib.sha256(recorded)
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() != record["json_sha256"]:
                raise ValueError(f"{driver}: regenerated observations differ from the publication")
        else:
            check_json(fresh, record)
        print(f"Reproduced {stem} with the simulator", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--restore-only", action="store_true", help="restore inputs and verify digests")
    opts.add_argument("--regenerate", type=Path, metavar="SIM", help="also rerun the pinned simulator checkout")
    parser.add_argument("--reference-simulator", "--guard-simulator", dest="guard_simulator", type=Path,
                        metavar="SIM", help="rerun the guarded return, stopped aisles, locking and wheel-feedback trials on the reference-smoothing revision")
    parser.add_argument("--original-model", type=Path, metavar="MODEL",
                        help="rerun with an authorized checkout of the original fixed-plant implementation")
    args = parser.parse_args()
    if args.guard_simulator and not args.regenerate:
        parser.error("--reference-simulator requires --regenerate")
    if args.original_model and not args.regenerate:
        parser.error("--original-model requires --regenerate")
    restore()
    if args.restore_only:
        return
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        audit(work)
        if args.regenerate:
            model = args.original_model.resolve() if args.original_model else "paper"
            regenerate(args.regenerate.resolve(), work, model, args.guard_simulator)


if __name__ == "__main__":
    main()
