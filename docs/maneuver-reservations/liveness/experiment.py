#!/usr/bin/env python3
"""Deterministic resource-level liveness experiments; no geometry or wheel model.

Every resource admission is performed by the unmodified public paper_controller.
The companion verifier reconstructs transfers and enumerates safe orders without
importing this generator or that controller. Finite runs witness counterexample
families; an infinite starvation claim requires the stated recurring workload.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent / "bypass" / "paper_controller.py"
SPEC = importlib.util.spec_from_file_location("liveness_paper_controller", KERNEL)
k = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = k
SPEC.loader.exec_module(k)


def token_name(token):
    return f"{token.kind}:{token.value}"


def key_tuple(key):
    return key["time"], key["serial"]


def make_model(routes):
    return k.Model(
        {r: tuple(k.Stage(f"{r}_s{i}", r, frozenset(resources))
                  for i, resources in enumerate(stages))
         for r, stages in routes.items()},
        frozenset(),
    )


def episodes(resource, count):
    stages = [set()]
    for _ in range(count):
        stages.extend([set(resource), set()])
    return stages


class Run:
    def __init__(self, name, scenario, policy, routes, parameters=None):
        self.name, self.scenario, self.policy = name, scenario, policy
        self.parameters = parameters or {}
        self.model = make_model(routes)
        self.state = k.initial_state(self.model)
        self.initial_state = self.frame(self.state)
        self.pending, self.events = {}, []
        self.serial = 0
        self.decision_index = 0

    def frame(self, state):
        return {
            "q": dict(sorted(state.q.items())),
            "target": {r: state.episode[r].target for r in sorted(state.q)},
            "owner": {token_name(t): r for t, r in sorted(state.owner.items())},
            "claims": {r: sorted(token_name(t) for t in k.claim(self.model, state, r))
                       for r in sorted(k.active_robots(state))},
            "safe_order": k.find_safe_order(self.model, state),
        }

    def transition(self, time, robot, operation, role):
        before = self.frame(self.state)
        function = k.commit_episode if operation == "open_episode" else k.advance
        self.state = function(self.model, self.state, robot)
        self.events.append(dict(kind=operation, time=time, robot=robot, role=role,
                                before=before, after=self.frame(self.state)))

    def new_key(self, time):
        key = {"time": time, "serial": self.serial}
        self.serial += 1
        return key

    def submit(self, time, ticket, robot, open_episode=True):
        assert ticket not in self.pending
        assert all(p["robot"] != robot for p in self.pending.values())
        if open_episode:
            self.transition(time, robot, "open_episode", "arriving_job")
        key = self.new_key(time)
        record = dict(ticket=ticket, robot=robot, original_key=key, scheduling_key=key)
        self.pending[ticket] = record
        self.events.append(dict(kind="submit", time=time, **record))

    def reset_retry(self, time, ticket):
        old = self.pending[ticket]
        new_key = self.new_key(time)
        self.pending[ticket] = {**old, "scheduling_key": new_key}
        self.events.append(dict(kind="reset_retry", time=time, ticket=ticket,
                                old_key=old["scheduling_key"], new_key=new_key))

    def hypothetical(self, robot):
        index = self.state.q[robot] + 1
        cover = self.model.stage(robot, index).cover
        owners = {t: r for t, r in self.state.owner.items() if r != robot}
        owners.update(dict.fromkeys(cover, robot))
        target = self.state.episode[robot].target
        if index == target:
            target = None
        return k.State(self.state.q | {robot: index},
                       self.state.episode | {robot: k.Episode(target)},
                       self.state.maneuver, owners)

    def dispatch(self, time):
        ordered = sorted(self.pending.values(), key=lambda p: key_tuple(p["scheduling_key"]))
        candidates, successful = [], {}
        before = self.frame(self.state)
        for p in ordered:
            robot = p["robot"]
            cover = self.model.stage(robot, self.state.q[robot] + 1).cover
            available = all(self.state.owner.get(t) in (None, robot) for t in cover)
            proposed = self.hypothetical(robot) if available else None
            try:
                accepted = k.advance(self.model, self.state, robot)
                assert proposed == accepted
                successful[p["ticket"]] = accepted
                reason = None
            except k.AdmissionError as exc:
                reason = str(exc)
                assert reason in {"occupied_token", "unsafe_allocation"}
            candidates.append(dict(ticket=p["ticket"], robot=robot,
                                   cover=sorted(token_name(t) for t in cover),
                                   available=available, eligible=reason is None,
                                   refusal=reason,
                                   proposed=self.frame(proposed) if proposed is not None else None))
        eligible = [p["ticket"] for p in ordered if p["ticket"] in successful]
        selected = eligible[0] if eligible else None
        if self.policy == "strict_head_of_line":
            selected = ordered[0]["ticket"] if ordered and ordered[0]["ticket"] in successful else None
        selected_record = self.pending.pop(selected) if selected is not None else None
        if selected is not None:
            self.state = successful[selected]
        self.events.append(dict(kind="decision", time=time, decision_index=self.decision_index,
                                policy=self.policy, pending=ordered, candidates=candidates,
                                eligible=eligible, selected=selected, before=before,
                                after=self.frame(self.state)))
        self.decision_index += 1
        return selected_record

    def finish(self, notes):
        decisions = [e for e in self.events if e["kind"] == "decision"]
        target = next(e for e in self.events if e["kind"] == "submit" and e["ticket"] == "B0")
        served = next((e for e in decisions if e["selected"] == "B0"), None)
        prefix = decisions[:decisions.index(served)] if served else decisions
        younger = older = eligible_overtakes = 0
        for e in prefix:
            if e["selected"] is None:
                continue
            chosen = next(p for p in e["pending"] if p["ticket"] == e["selected"])
            if key_tuple(chosen["original_key"]) > key_tuple(target["original_key"]):
                younger += 1
            else:
                older += 1
            eligible_overtakes += int("B0" in e["eligible"])
        frames = [self.initial_state]
        for e in self.events:
            if "after" in e:
                frames.append(e["after"])
        max_holders = max(len({r for t, r in f["owner"].items() if t.startswith("resource:")}) for f in frames)
        summary = dict(
            target="B0", original_submission=target["original_key"]["time"],
            grant_time=served["time"] if served else None,
            waiting_ticks=served["time"] - target["original_key"]["time"] if served else None,
            younger_grants_before_target=younger,
            older_grants_before_target=older,
            grants_while_target_eligible=eligible_overtakes,
            target_admissible_opportunities=sum("B0" in e["eligible"] for e in decisions),
            decisions=len(decisions), max_resource_holders=max_holders,
            max_pending_tickets=max(len(e["pending"]) for e in decisions),
            occupied_refusals=sum(c["refusal"] == "occupied_token" for e in decisions
                                 for c in e["candidates"] if c["ticket"] == "B0"),
            banker_refusals=sum(c["refusal"] == "unsafe_allocation" for e in decisions
                               for c in e["candidates"] if c["ticket"] == "B0"),
        )
        return dict(id=self.name, scenario=self.scenario, policy=self.policy,
                    parameters=self.parameters, notes=notes,
                    model={r: [dict(name=s.name, resources=sorted(s.resources)) for s in route]
                           for r, route in sorted(self.model.routes.items())},
                    initial_state=self.initial_state, events=self.events, summary=summary)


def alternating(n, policy="oldest_admissible"):
    r = Run(f"alternating_{n}_{policy}", "alternating_resource_availability", policy,
            {"A": episodes({"x"}, n // 2 + 1), "B": episodes({"x", "y"}, 1),
             "C": episodes({"y"}, (n + 1) // 2)},
            dict(later_jobs=n, holding_ticks=2))
    r.transition(0, "A", "open_episode", "initial_holder")
    r.transition(0, "A", "advance", "initial_grant")
    r.submit(0, "B0", "B")
    releases = {"A": 2}
    for time in range(n + 3):
        for robot in sorted([a for a, end in releases.items() if end == time]):
            r.transition(time, robot, "advance", "release_after_two_ticks")
            del releases[robot]
        if 1 <= time <= n:
            r.submit(time, f"J{time - 1}", "C" if time % 2 else "A")
        chosen = r.dispatch(time)
        if chosen and chosen["ticket"] == "B0":
            break
        if chosen:
            releases[chosen["robot"]] = time + 2
    result = r.finish("Three robots, two unit-capacity resources. Each background holding lasts exactly two ticks. "
                      "After each release another holder still blocks B; no within-tick race is needed. "
                      "The finite stream drains, so B is eventually served. An infinite stream is a separate workload assumption.")
    s = result["summary"]
    if policy == "oldest_admissible":
        assert s["grant_time"] == n + 2 and s["younger_grants_before_target"] == n
        assert s["grants_while_target_eligible"] == 0 and s["max_resource_holders"] == 2
        assert s["max_pending_tickets"] <= 2
    else:
        assert s["grant_time"] == 2 and s["younger_grants_before_target"] == 0
    return result


def free_but_unsafe():
    r = Run("free_but_banker_unsafe", "banker_admissibility", "oldest_admissible",
            {"H": [set(), {"y"}, {"x"}, set()], "B": [set(), {"x"}, {"y"}, set()],
             "C": episodes({"x"}, 1)})
    r.transition(0, "H", "open_episode", "initial_holder")
    r.transition(0, "H", "advance", "initial_grant")
    r.submit(0, "B0", "B")
    r.dispatch(0)
    r.submit(1, "C0", "C")
    assert r.dispatch(1)["ticket"] == "C0"
    r.dispatch(2)
    r.transition(3, "C", "advance", "scheduled_completion")
    r.dispatch(3)
    r.transition(3, "H", "advance", "assumed_holder_continuation")
    r.dispatch(3)
    r.transition(4, "H", "advance", "assumed_holder_completion")
    assert r.dispatch(4)["ticket"] == "B0"
    result = r.finish("B asks for free x but would retain a future claim to y; H holds y and still claims x. "
                      "C can take x because its remaining claim is only its private terminal stage. "
                      "H is explicitly scheduled to continue at tick 3 and finish at tick 4; this is not a fairness conclusion.")
    assert result["summary"]["banker_refusals"] == 3
    return result


def head_of_line_banker(policy):
    r = Run(f"banker_head_of_line_{policy}", "head_of_line_banker_control", policy,
            {"H": [set(), {"y"}, {"x"}, set()], "B": [set(), {"x"}, {"y"}, set()]})
    r.transition(0, "H", "open_episode", "initial_holder")
    r.transition(0, "H", "advance", "initial_grant")
    r.submit(0, "B0", "B")
    r.submit(0, "H1", "H", open_episode=False)
    chosen = r.dispatch(0)
    if policy == "oldest_admissible":
        assert chosen["ticket"] == "H1"
        r.transition(1, "H", "advance", "holder_completion")
        assert r.dispatch(1)["ticket"] == "B0"
    else:
        assert chosen is None
        assert r.dispatch(1) is None
    return r.finish("The oldest request B has a free cover but fails Banker. The younger request H1 is safe "
                    "and advances the existing holder so y can be released. Strict head-of-line service idles in an unchanged "
                    "safe state. With no arrivals or autonomous releases this is a deterministic stuttering state, not a universal FIFO remedy.")


def reset_age(n, reset):
    policy = "reset_on_retry" if reset else "oldest_admissible"
    r = Run(f"retry_age_{n}_{policy}", "original_age_vs_retry_age", policy,
            {"A": episodes({"x", "y"}, n // 2 + 1), "B": episodes({"x", "y"}, 1),
             "C": episodes({"x", "y"}, (n + 1) // 2)},
            dict(later_jobs=n, holding_ticks=2, reset_pending_timestamp=reset))
    r.transition(0, "A", "open_episode", "initial_holder")
    r.transition(0, "A", "advance", "initial_grant")
    r.submit(0, "B0", "B")
    releases = {"A": 2}
    for time in range(2 * n + 3):
        for robot in sorted([a for a, end in releases.items() if end == time]):
            r.transition(time, robot, "advance", "release_after_two_ticks")
            del releases[robot]
        if time % 2 and time <= 2 * n - 1:
            j = (time - 1) // 2
            r.submit(time, f"J{j}", "C" if j % 2 == 0 else "A")
            if reset:
                r.reset_retry(time, "B0")
        chosen = r.dispatch(time)
        if chosen and chosen["ticket"] == "B0":
            break
        if chosen:
            releases[chosen["robot"]] = time + 2
    result = r.finish("The tagged logical job keeps its original submission record. In the reset arm only its scheduling "
                      "key is refreshed after each newer request arrives while resources are occupied. At every release B is "
                      "individually admissible; the new effective key lets the younger logical job win. Ties use a monotone serial.")
    s = result["summary"]
    assert s["grant_time"] == (2 * n + 2 if reset else 2)
    assert s["younger_grants_before_target"] == (n if reset else 0)
    assert s["grants_while_target_eligible"] == (n if reset else 0)
    assert s["max_pending_tickets"] <= 2
    return result


def opportunity_bound():
    pending = [{"ticket": f"O{i}", "serial": i} for i in range(2)] + [{"ticket": "B0", "serial": 2}]
    events, next_serial = [], 3
    for slot in range(1, 10):
        if slot % 3:
            ticket = f"Y{next_serial - 3}"
            pending.append({"ticket": ticket, "serial": next_serial})
            next_serial += 1
            eligible = [ticket]
        else:
            eligible = [p["ticket"] for p in pending if p["ticket"] == "B0" or p["ticket"].startswith("O")]
        selected = min((p for p in pending if p["ticket"] in eligible), key=lambda p: p["serial"])
        events.append(dict(slot=slot, pending=list(pending), eligible=eligible, selected=selected["ticket"]))
        pending.remove(selected)
    return dict(id="opportunity_bound_m2_gap3", kind="abstract_admissibility_mask",
                parameters=dict(older_pending=2, maximum_opportunity_gap=3),
                notes="An abstract mask trace, not a paper-controller or robot run. It saturates the eligible-opportunity "
                      "bound: two older grants then B at its third admissible opportunity, slot 9. Six younger grants occur while B is ineligible.",
                events=events,
                summary=dict(target="B0", grant_time=9, waiting_ticks=9,
                             younger_grants_before_target=6, older_grants_before_target=2,
                             grants_while_target_eligible=2, target_admissible_opportunities=3))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O: assertions are part of the experiment checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    resource_runs = [alternating(n) for n in (8, 32, 128)]
    resource_runs += [alternating(8, "strict_head_of_line"), free_but_unsafe()]
    resource_runs += [head_of_line_banker(p) for p in ("oldest_admissible", "strict_head_of_line")]
    resource_runs += [reset_age(n, reset) for n in (8, 32) for reset in (False, True)]
    abstract_runs = [opportunity_bound()]
    report = dict(schema="mmrs-resource-liveness-v1", source_commit="368bc7b08c86b1db1f8caaecd082beb8ffb74fed",
                  kernel_path="docs/maneuver-reservations/bypass/paper_controller.py",
                  kernel_sha256=hashlib.sha256(KERNEL.read_bytes()).hexdigest(),
                  units="abstract integer ticks; no physical-time calibration",
                  resource_runs=resource_runs, abstract_runs=abstract_runs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "resource_liveness.json"
    path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    fields = ["id", "kind", "policy", "later_jobs", "older_pending", "maximum_opportunity_gap",
              "grant_time", "waiting_ticks", "younger_grants_before_target", "older_grants_before_target",
              "grants_while_target_eligible", "target_admissible_opportunities", "max_resource_holders",
              "max_pending_tickets",
              "occupied_refusals", "banker_refusals"]
    with (args.output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for r in resource_runs + abstract_runs:
            writer.writerow(dict(id=r["id"], kind=r.get("kind", r.get("scenario")), policy=r.get("policy", "oldest_admissible"),
                                 **r.get("parameters", {}), **r["summary"]))
    print(json.dumps({"report": str(path), "resource_runs": len(resource_runs), "abstract_runs": len(abstract_runs),
                      "summary": [{"id": r["id"], **r["summary"]} for r in resource_runs + abstract_runs]}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
