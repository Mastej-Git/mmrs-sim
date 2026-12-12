"""Write the manuscript table directly from the independently replayed aisle trials."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {
    "cross_reference": "Crossing, reference",
    "cross_early": "Crossing, early",
    "cross_late": "Crossing, late",
    "cross_partition": "Crossing, stage boundary shifted",
    "cross_right": "Crossing, opposite bend",
    "parallel_toward": "Near parallel aisle, towards B",
    "parallel_away": "Near parallel aisle, away from B",
    "parallel_far": "Far parallel aisle, towards B",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parents[1]/"bypass/revised_aisles_verified.json")
    parser.add_argument("--output", type=Path, default=HERE/"revised-aisles-rows.tex")
    args = parser.parse_args()
    layouts = json.loads(args.data.read_text())["layouts"]
    if {layout["name"] for layout in layouts} != LABELS.keys() or len(layouts) != len(LABELS):
        raise ValueError("the verified eight-layout matrix is incomplete")
    rows = []
    for layout in layouts:
        clock, = [c for c in layout["clocks"] if c["dt"] == .05 and c["h"] == .01]
        p = clock["policies"]
        verdict = "Yes" if p["native_offer"]["verdict"] == "accepted" else "No"
        if p["fixed_offer"]["verdict"] != "accepted":
            raise ValueError("update the table caption for fixed-plant refusals")
        times = [p[key]["fleet_s"] for key in ("native_nominal", "native_offer", "fixed_nominal", "fixed_offer")]
        row = [LABELS[layout["name"]], verdict, *(f"{value:.2f}" for value in times)]
        rows.append(" & ".join(row) + r" \\")
    args.output.write_text("\\newcommand{\\RevisedAisleRows}{%\n" + "\n".join(rows) + "%\n}\n")


if __name__ == "__main__":
    main()
