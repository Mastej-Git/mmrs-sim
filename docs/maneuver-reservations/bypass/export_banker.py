"""Export the fixed-plant Banker's orders directly from the stopped-bypass log."""
import argparse
import gzip
import json
from pathlib import Path


PREAMBLE = """import MMRS.V09.Checkers

/-! Generated from the reported fixed-plant events. Each frame uses the active
robots, token owners, episode claims and safe order recorded after an event.
A refusal records the surviving state. The geometry is checked separately. -/

namespace StoppedBypass
open MMRS.Banker

structure Frame where
  active : List String
  owners : List (String × String)
  claims : List (String × List String)
  order : List String

def Frame.banker (f : Frame) : State String String where
  active := f.active.toFinset
  owner k := f.owners.lookup k
  claim r := (f.claims.lookup r).getD [] |>.toFinset

def Frame.passes (f : Frame) := f.banker.checkSafeOrder f.order

def frames : List Frame := ["""

POSTAMBLE = """]

theorem recorded_orders : frames.all Frame.passes = true := by decide +kernel

theorem recorded_states_safe {f : Frame} (hf : f ∈ frames) : f.banker.Safe :=
  State.checkSafeOrder_sound _ _ ((List.all_eq_true.mp recorded_orders) f hf)

end StoppedBypass"""


def atom(s):
    if not isinstance(s, str) or not s.isascii():
        raise ValueError(f"Unexpected token {s!r}")
    return json.dumps(s)


def strings(values):
    return "[" + ", ".join(atom(s) for s in values) + "]"


def bindings(mapping, value_repr):
    return "[" + ", ".join(
        f"({atom(key)}, {value_repr(value)})" for key, value in sorted(mapping.items())
    ) + "]"


def encode_frame(frame):
    values = [
        strings(frame["active"]),
        bindings(frame["owners"], atom),
        bindings(frame["claims"], strings),
        strings(frame["order"]),
    ]
    return "  ⟨" + ", ".join(values) + "⟩"


def layout_orders(layouts):
    # The same abstract allocation often survives several events or clocks.
    # Prove each distinct input to the checker once, with its multiplicity.
    representatives = {}
    counts = {}
    for layout in layouts:
        for clock in ("runs", "live"):
            for run in layout[clock]:
                for event in run["events"]:
                    if "state" in event:
                        frame = encode_frame(event["state"])
                        counts[frame] = counts.get(frame, 0) + 1
                        label = f"{layout['name']}, {clock}, {run['policy']}, {event['kind']}"
                        representatives.setdefault(frame, label)
    rows = [
        f"  -- {representatives[frame]} ({count} matching event records)\n{frame}"
        for frame, count in counts.items()
    ]
    return rows, sum(counts.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.trials, "rt") as source:
        report = json.load(source)
    if "layouts" in report:
        frames, count = layout_orders(report["layouts"])
        namespace = "StoppedLayoutOrders"
    else:
        frames = []
        for run in report["runs"]:
            for event in run["events"]:
                if "state" in event:
                    label = f"{run['policy']}, dt={run['dt_s']} s, {event['t_s']} s, {event['kind']}"
                    frames.append("  -- " + label + "\n" + encode_frame(event["state"]))
        count = len(frames)
        namespace = "StoppedBypass"
    if not frames:
        raise ValueError("No fixed-plant snapshots in the log")
    # Substitute only in the template. Token IDs are part of the checked input.
    pre = PREAMBLE.replace("namespace StoppedBypass", f"namespace {namespace}")
    post = POSTAMBLE.replace("end StoppedBypass", f"end {namespace}")
    args.output.write_text(pre + "\n" + ",\n".join(frames) + "\n" + post + "\n")
    print(f"Exported {len(frames)} frames representing {count} event records.")


if __name__ == "__main__":
    main()
