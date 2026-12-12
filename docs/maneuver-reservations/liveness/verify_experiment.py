#!/usr/bin/env python3
"""Independent exact replay of resource_liveness.json using only Python's stdlib.

Does not import experiment.py or paper_controller.py. It reconstructs stage
covers, claims, atomic transfers, request identity and scheduling order, and
enumerates every completion permutation of each small active set. This checks
finite evidence, not an infinite temporal theorem or a physical-time bound.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
COUNTS = dict(frames=0, permutations=0, safe_frames=0, unsafe_proposals=0,
              decisions=0, candidates=0, released_holding_intervals=0)


def key_tuple(key):
    return key["time"], key["serial"]


def cover(model, robot, index):
    stage = model[robot][index]
    return {f"guard:{stage['name']}"} | {f"resource:{x}" for x in stage["resources"]}


def claims(model, q, target):
    result = {}
    for robot, end in sorted(target.items()):
        if end is not None:
            tokens = set()
            for index in range(q[robot] + 1, end + 1):
                tokens |= cover(model, robot, index)
            result[robot] = sorted(tokens)
    return result


def core(frame):
    return {name: frame[name] for name in ("q", "target", "owner", "claims")}


def rebuilt(model, q, target, owner):
    return dict(q=q, target=target, owner=owner, claims=claims(model, q, target))


def enumerate_orders(frame):
    valid = []
    for order in itertools.permutations(sorted(frame["claims"])):
        COUNTS["permutations"] += 1
        completed = set()
        for robot in order:
            if any(frame["owner"].get(token) not in {None, robot} | completed
                   for token in frame["claims"][robot]):
                break
            completed.add(robot)
        else:
            valid.append(order)
    return valid


def check_frame(frame, model, actual=True):
    COUNTS["frames"] += 1
    assert set(frame["q"]) == set(model) == set(frame["target"])
    owners = {}
    for robot, index in frame["q"].items():
        assert 0 <= index < len(model[robot])
        for token in cover(model, robot, index):
            assert token not in owners, "two robots own the same exclusive token"
            owners[token] = robot
        end = frame["target"][robot]
        if end is not None:
            assert index < end < len(model[robot])
            assert not model[robot][end]["resources"]
    assert frame["owner"] == owners
    assert frame["claims"] == claims(model, frame["q"], frame["target"])
    valid = enumerate_orders(frame)
    witness = frame["safe_order"]
    if valid:
        assert witness is not None and tuple(witness) in valid
        COUNTS["safe_frames"] += 1
    else:
        assert witness is None
        COUNTS["unsafe_proposals"] += 1
    if actual:
        assert valid, "an executed state is Banker-unsafe"
    return bool(valid)


def proposed_advance(frame, model, robot):
    assert frame["target"][robot] is not None
    index = frame["q"][robot] + 1
    required = cover(model, robot, index)
    assert all(frame["owner"].get(token) in (None, robot) for token in required)
    q, target = dict(frame["q"]), dict(frame["target"])
    q[robot] = index
    if index == target[robot]:
        target[robot] = None
    owner = {t: r for t, r in frame["owner"].items() if r != robot}
    owner.update(dict.fromkeys(required, robot))
    return rebuilt(model, q, target, owner)


def resource_holders(frame):
    return {r for t, r in frame["owner"].items() if t.startswith("resource:")}


def check_resource_run(run):
    model = run["model"]
    names = [s["name"] for stages in model.values() for s in stages]
    assert len(names) == len(set(names))
    current = run["initial_state"]
    assert core(current) == rebuilt(model, dict.fromkeys(model, 0), dict.fromkeys(model),
                                     {f"guard:{stages[0]['name']}": r for r, stages in model.items()})
    check_frame(current, model)
    pending, identities, served = {}, {}, set()
    serial, last_time, index = 0, -1, 0
    decisions, actual_frames, holding_start, holding_lengths = [], [current], {}, []
    for event in run["events"]:
        time, kind = event["time"], event["kind"]
        assert isinstance(time, int) and time >= last_time
        last_time = time
        before = current
        if kind in {"open_episode", "advance"}:
            assert core(event["before"]) == core(current)
            robot = event["robot"]
            if kind == "open_episode":
                assert current["target"][robot] is None
                assert not model[robot][current["q"][robot]]["resources"]
                target = dict(current["target"])
                target[robot] = next(j for j in range(current["q"][robot] + 1, len(model[robot]))
                                     if not model[robot][j]["resources"])
                expected = rebuilt(model, current["q"], target, current["owner"])
            else:
                expected = proposed_advance(current, model, robot)
            assert core(event["after"]) == expected
            check_frame(event["after"], model)
            current = event["after"]
        elif kind == "submit":
            ticket, robot = event["ticket"], event["robot"]
            assert ticket not in identities and ticket not in served
            assert all(p["robot"] != robot for p in pending.values())
            assert current["target"][robot] is not None
            assert event["original_key"] == {"time": time, "serial": serial}
            assert event["scheduling_key"] == event["original_key"]
            serial += 1
            p = {name: event[name] for name in ("ticket", "robot", "original_key", "scheduling_key")}
            identities[ticket] = p
            pending[ticket] = p
        elif kind == "reset_retry":
            assert run["policy"] == "reset_on_retry"
            ticket = event["ticket"]
            assert event["old_key"] == pending[ticket]["scheduling_key"]
            assert event["new_key"] == {"time": time, "serial": serial}
            serial += 1
            pending[ticket] = {**pending[ticket], "scheduling_key": event["new_key"]}
        elif kind == "decision":
            COUNTS["decisions"] += 1
            assert event["decision_index"] == index
            index += 1
            assert core(event["before"]) == core(current)
            check_frame(event["before"], model)
            ordered = sorted(pending.values(), key=lambda p: key_tuple(p["scheduling_key"]))
            assert event["pending"] == ordered
            assert [c["ticket"] for c in event["candidates"]] == [p["ticket"] for p in ordered]
            eligible, proposals = [], {}
            for candidate, p in zip(event["candidates"], ordered):
                COUNTS["candidates"] += 1
                assert p["original_key"] == identities[p["ticket"]]["original_key"]
                if run["policy"] != "reset_on_retry":
                    assert p["scheduling_key"] == p["original_key"]
                robot = p["robot"]
                required = cover(model, robot, current["q"][robot] + 1)
                available = all(current["owner"].get(t) in (None, robot) for t in required)
                assert candidate["robot"] == robot and candidate["cover"] == sorted(required)
                assert candidate["available"] == available
                if available:
                    proposed = candidate["proposed"]
                    assert core(proposed) == proposed_advance(current, model, robot)
                    safe = check_frame(proposed, model, actual=False)
                    reason = None if safe else "unsafe_allocation"
                else:
                    assert candidate["proposed"] is None
                    safe, reason = False, "occupied_token"
                assert candidate["eligible"] == safe and candidate["refusal"] == reason
                if safe:
                    eligible.append(p["ticket"])
                    proposals[p["ticket"]] = candidate["proposed"]
            assert event["eligible"] == eligible
            expected_choice = eligible[0] if eligible else None
            if run["policy"] == "strict_head_of_line":
                expected_choice = ordered[0]["ticket"] if ordered and ordered[0]["ticket"] in eligible else None
            assert event["selected"] == expected_choice
            if expected_choice is not None:
                assert expected_choice not in served
                served.add(expected_choice)
                if run["policy"] == "oldest_admissible" and "B0" in eligible and expected_choice != "B0":
                    assert key_tuple(pending[expected_choice]["original_key"]) < key_tuple(pending["B0"]["original_key"])
                current = proposals[expected_choice]
                del pending[expected_choice]
            assert core(event["after"]) == core(current)
            check_frame(event["after"], model)
            current = event["after"]
            decisions.append(event)
        else:
            raise AssertionError(f"unknown event {kind}")
        if "after" in event:
            old_holders, new_holders = resource_holders(before), resource_holders(current)
            for robot in new_holders - old_holders:
                holding_start[robot] = time
            for robot in old_holders - new_holders:
                holding_lengths.append(time - holding_start.pop(robot))
            actual_frames.append(current)
    if "holding_ticks" in run["parameters"]:
        assert holding_lengths and set(holding_lengths) == {run["parameters"]["holding_ticks"]}
        COUNTS["released_holding_intervals"] += len(holding_lengths)
    target = identities["B0"]
    granted = next((e for e in decisions if e["selected"] == "B0"), None)
    prefix = decisions[:decisions.index(granted)] if granted else decisions
    older = younger = eligible_overtakes = 0
    for event in prefix:
        chosen = event["selected"]
        if chosen is None:
            continue
        if key_tuple(identities[chosen]["original_key"]) < key_tuple(target["original_key"]):
            older += 1
        else:
            younger += 1
        eligible_overtakes += int("B0" in event["eligible"])
    summary = dict(target="B0", original_submission=target["original_key"]["time"],
                   grant_time=granted["time"] if granted else None,
                   waiting_ticks=granted["time"] - target["original_key"]["time"] if granted else None,
                   younger_grants_before_target=younger, older_grants_before_target=older,
                   grants_while_target_eligible=eligible_overtakes,
                   target_admissible_opportunities=sum("B0" in e["eligible"] for e in decisions),
                   decisions=len(decisions), max_resource_holders=max(map(lambda f: len(resource_holders(f)), actual_frames)),
                   max_pending_tickets=max(len(e["pending"]) for e in decisions),
                   occupied_refusals=sum(c["refusal"] == "occupied_token" for e in decisions for c in e["candidates"] if c["ticket"] == "B0"),
                   banker_refusals=sum(c["refusal"] == "unsafe_allocation" for e in decisions for c in e["candidates"] if c["ticket"] == "B0"))
    assert summary == run["summary"]
    scenario, policy = run["scenario"], run["policy"]
    if scenario == "alternating_resource_availability":
        n = run["parameters"]["later_jobs"]
        assert summary["grant_time"] == (n + 2 if policy == "oldest_admissible" else 2)
        assert younger == (n if policy == "oldest_admissible" else 0)
        assert eligible_overtakes == 0
        if policy == "oldest_admissible":
            assert summary["max_pending_tickets"] <= 2
    elif scenario == "original_age_vs_retry_age":
        n = run["parameters"]["later_jobs"]
        assert summary["grant_time"] == (2 * n + 2 if policy == "reset_on_retry" else 2)
        assert eligible_overtakes == younger == (n if policy == "reset_on_retry" else 0)
        assert summary["max_pending_tickets"] <= 2
    elif scenario == "head_of_line_banker_control" and policy == "strict_head_of_line":
        assert len(decisions) == 2 and core(decisions[0]["before"]) == core(decisions[1]["after"])
        assert decisions[0]["pending"] == decisions[1]["pending"]
        assert all(e["selected"] is None and e["eligible"] == ["H1"] for e in decisions)
    return {"id": run["id"], **summary}


def check_abstract(run):
    assert run["kind"] == "abstract_admissibility_mask"
    known, previous, selected_before = {}, set(), None
    eligible_slots, older, younger, eligible_overtakes = [], 0, 0, 0
    grant = None
    for slot, event in enumerate(run["events"], 1):
        assert event["slot"] == slot
        pending = {p["ticket"]: p["serial"] for p in event["pending"]}
        assert len(pending) == len(event["pending"])
        for ticket, serial in pending.items():
            if ticket in known:
                assert known[ticket] == serial
            else:
                assert serial not in known.values()
                known[ticket] = serial
        if previous:
            assert previous - {selected_before} <= set(pending)
            assert selected_before not in pending
        assert set(event["eligible"]) <= set(pending)
        chosen = min(event["eligible"], key=pending.get)
        assert event["selected"] == chosen
        if "B0" in event["eligible"]:
            eligible_slots.append(slot)
        if chosen == "B0":
            grant = slot
        else:
            older += int(pending[chosen] < pending["B0"])
            younger += int(pending[chosen] > pending["B0"])
            eligible_overtakes += int("B0" in event["eligible"])
            if "B0" in event["eligible"]:
                assert pending[chosen] < pending["B0"]
        previous, selected_before = set(pending), chosen
    m, gap = run["parameters"]["older_pending"], run["parameters"]["maximum_opportunity_gap"]
    assert m == sum(p["serial"] < 2 for p in run["events"][0]["pending"])
    assert eligible_slots == [3, 6, 9]
    assert max(b - a for a, b in zip([0] + eligible_slots, eligible_slots)) <= gap
    assert grant == (m + 1) * gap
    summary = dict(target="B0", grant_time=grant, waiting_ticks=grant,
                   younger_grants_before_target=younger, older_grants_before_target=older,
                   grants_while_target_eligible=eligible_overtakes, target_admissible_opportunities=len(eligible_slots))
    assert summary == run["summary"]
    return {"id": run["id"], **summary}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O: assertions are part of this verifier.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=HERE / "outputs" / "resource_liveness.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    raw = args.report.read_bytes()
    report = json.loads(raw)
    assert report["schema"] == "mmrs-resource-liveness-v1"
    kernel = HERE.parent / "bypass" / "paper_controller.py"
    assert hashlib.sha256(kernel.read_bytes()).hexdigest() == report["kernel_sha256"]
    results = [check_resource_run(r) for r in report["resource_runs"]]
    results += [check_abstract(r) for r in report["abstract_runs"]]
    csv_path = args.report.with_name("summary.csv")
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["id"] for r in rows] == [r["id"] for r in results]
    for row, result in zip(rows, results):
        for field in set(row) & set(result):
            expected = "" if result[field] is None else str(result[field])
            assert row[field] == expected, (field, row[field], expected)
    output = dict(status="passed", independent_method="stage-transfer reconstruction and exhaustive completion-order permutations",
                  resource_runs=len(report["resource_runs"]), abstract_runs=len(report["abstract_runs"]),
                  report_sha256=hashlib.sha256(raw).hexdigest(), checked=COUNTS,
                  boundary="Finite resource traces only; no physical-time calibration and no production-scheduler refinement.",
                  results=results)
    text = json.dumps(output, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
