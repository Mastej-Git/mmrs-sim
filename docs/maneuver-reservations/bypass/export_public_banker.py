"""Generate the standalone Lean 4 certificate for both sets of fixed-plant snapshots."""

import argparse
import gzip
import json
from pathlib import Path
from textwrap import wrap

from export_banker import encode_frame

HERE = Path(__file__).resolve().parent

PREAMBLE = """import Std

/-! Generated from the stopped-workstation and multi-layout simulator logs.
Check with Lean 4.28.0. Only its standard library is needed. The index lists
contain one entry per fixed-plant event snapshot in source order. Equal
allocations share a frame; the two experiments retain separate index lists. -/

namespace PublicBankerOrders

structure Frame where
  active : List String
  owners : List (String × String)
  claims : List (String × List String)
  order : List String

/-- Each active robot occurs exactly once in the proposed order. Owner keys
(token IDs) and claim keys (robot IDs) are unique. Each active robot has a
claim. For each token in its claim, any existing owner is the robot itself
or a robot earlier in the order. A token without an owner is free. Robots
with closed episodes can still own tokens and are absent from the order. -/
def Frame.ValidOrder (f : Frame) : Prop :=
  f.active.Nodup ∧ f.order.Perm f.active ∧
  (f.owners.map Prod.fst).Nodup ∧ (f.claims.map Prod.fst).Nodup ∧
  ∀ r ∈ f.order, ∃ claim ∈ f.claims, claim.1 = r ∧
    ∀ token ∈ claim.2, ∀ owner ∈ f.owners, owner.1 = token →
      owner.2 = r ∨ owner.2 ∈ f.order.takeWhile (· != r)

instance (f : Frame) : Decidable f.ValidOrder := by
  unfold Frame.ValidOrder
  infer_instance

/-- The suffix of A's episode requires a token still held by B. -/
private def testFrame : Frame :=
  ⟨["A", "B"], [("crossing", "B")], [("A", ["crossing"]), ("B", [])], ["B", "A"]⟩

example : testFrame.ValidOrder := by decide +kernel
example : ¬ ({ testFrame with order := ["A", "B"] } : Frame).ValidOrder := by decide +kernel
example : ¬ ({ testFrame with order := ["B", "B"] } : Frame).ValidOrder := by decide +kernel
example : ¬ ({ testFrame with owners := [("crossing", "B"), ("crossing", "A")] } : Frame).ValidOrder := by decide +kernel
example : ¬ ({ testFrame with claims := [("A", []), ("A", ["crossing"]), ("B", [])] } : Frame).ValidOrder := by decide +kernel

def frames : List Frame := [
"""

THEOREMS = """
theorem record_counts :
    workstation.length = 66 ∧ layouts.length = 580 := by decide +kernel

theorem allocation_orders : frames.all (fun f => decide f.ValidOrder) = true := by decide +kernel

theorem valid_indices :
    (workstation ++ layouts).all (fun i => decide (i < frames.length)) = true := by decide +kernel

/-- Every recorded occurrence resolves to a frame with a valid order for the
current episode claims. This is a finite decision certificate on the logged
states; geometry and correspondence with the simulator have separate checks. -/
theorem every_record {i : Nat} (hi : i ∈ workstation ∨ i ∈ layouts) :
    ∃ f, frames[i]? = some f ∧ f.ValidOrder := by
  have within : i < frames.length := of_decide_eq_true
    ((List.all_eq_true.mp valid_indices) i (List.mem_append.mpr hi))
  exact ⟨frames[i], List.getElem?_eq_getElem within,
    of_decide_eq_true ((List.all_eq_true.mp allocation_orders) _ (List.getElem_mem within))⟩

end PublicBankerOrders
"""


def read(path):
    with gzip.open(path, "rt") as source:
        return json.load(source)


def generate(trials, layouts):
    indices = {}

    def record_indices(runs):
        return [
            indices.setdefault(encode_frame(event["state"]), len(indices))
            for run in runs
            for event in run["events"]
            if "state" in event
        ]

    workstation = record_indices(trials["runs"])
    matrix = record_indices(
        run
        for case in layouts["layouts"]
        for arm in ("runs", "live")
        for run in case[arm]
    )
    lines = [PREAMBLE + ",\n".join(indices) + "\n]\n"]
    for name, ids in [("workstation", workstation), ("layouts", matrix)]:
        rows = wrap(", ".join(map(str, ids)), width=95)
        lines.append(
            f"def {name} : List Nat := [\n"
            + "\n".join("  " + r for r in rows)
            + "\n]\n"
        )
    return "\n".join(lines) + THEOREMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=HERE / "trials.json.gz")
    parser.add_argument("--layouts", type=Path, default=HERE / "layouts.json.gz")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(generate(read(args.trials), read(args.layouts)))


if __name__ == "__main__":
    main()
