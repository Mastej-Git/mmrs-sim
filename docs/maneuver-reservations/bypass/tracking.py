"""Differential-drive experiment driven by the simulator's stopped-bypass references.

The physical plant starts at the stopped offer, with a specified measured centre
offset of A. The supervisor supplies the nominal permission sequence and path
progress. A physical acceptance adapter may refuse those commands and brake the
fleet. Physical poses are independently integrated, never projected onto a path.
"""
import argparse
from dataclasses import dataclass, replace
import gzip
import heapq
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REVISION = "31d5c1541735beeec57b5bbb35cafcefd47428ab"
NAMES = ("A", "B")
KX, KY, KTH = 3.0, 40.0, 10.0
GOAL_TOLERANCE = 0.005
FINE_STEPS = (0.01, 0.005)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def angle(theta):
    return math.atan2(math.sin(theta), math.cos(theta))


def clamp(value, limit):
    return max(-limit, min(limit, value))


def xy_gap(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class CurveChain:
    def __init__(self, path):
        from control import Bezier
        from control.PathCoordinate import PathCoordinate
        self.curves = path
        self.coord = PathCoordinate(path)
        self.bezier = Bezier

    def pose(self, s):
        k, t = self.coord.locate(s)
        c = self.curves[k]
        x, y = self.bezier.point(c, t)
        tangent = self.bezier.unit_tangent(c, t)
        return float(x), float(y), math.atan2(tangent[1], tangent[0])


@dataclass
class Plant:
    x: float
    y: float
    theta: float
    left: float
    right: float

    def record(self):
        return [self.x, self.y, self.theta, self.left, self.right]

    def follow(self, start, end, ds, dt, *, feedback="kanayama"):
        """Track a forward timed reference, braking on a stationary interval.

        Kanayama et al. (IROS 1991) and the Samson-family tracker use the
        same reference twist and pose error in the actual robot's frame.
        For the latter see De Luca, Oriolo & Vendittelli (2001), §5.3,
        Eqs. (5.5) and (5.11). Choosing k3(v) = KTH * v for v > 0 matches
        the linearized yaw corrections of both laws at every moving speed.
        """
        if feedback not in ("kanayama", "samson"):
            raise ValueError(f"unknown feedback law: {feedback!r}")
        vr = ds / dt
        if vr < 1e-10:
            return 0.0, 0.0   # maintain an authorised stationary reference
        dx, dy = start[0]-self.x, start[1]-self.y
        c, s = math.cos(self.theta), math.sin(self.theta)
        ex, ey = c*dx+s*dy, -s*dx+c*dy
        ea = angle(start[2] - self.theta)
        wr = angle(end[2]-start[2]) / dt
        velocity = vr*math.cos(ea) + KX*ex
        if feedback == "kanayama":
            return velocity, wr + vr*(KY*ey + KTH*math.sin(ea))
        sinc = math.sin(ea)/ea if ea != 0.0 else 1.0
        return velocity, wr + vr*(KY*ey*sinc + KTH*ea)

    def advance(self, target, dt, profile):
        v, omega = target
        omega = clamp(omega, profile.max_angular_speed)
        left = v - 0.5*profile.wheel_separation*omega
        right = v + 0.5*profile.wheel_separation*omega
        scale = max(1.0, abs(left)/profile.max_wheel_speed, abs(right)/profile.max_wheel_speed)
        left, right = left/scale, right/scale
        # Interpolate both wheel commands with one rate limiter; convexity
        # preserves the speed and yaw constraints as the wheels approach target.
        dleft, dright = left-self.left, right-self.right
        ramp = min(1.0, profile.max_acceleration*dt/max(abs(dleft), abs(dright), 1e-15))
        self.left += ramp*dleft
        self.right += ramp*dright
        if ramp == 1.0:
            self.left, self.right = left, right
        velocity = (self.left+self.right)/2
        turn = (self.right-self.left)/profile.wheel_separation
        half = turn*dt/2
        advance = velocity*dt*(math.sin(half)/half if abs(half)>1e-10 else 1.0)
        self.x += advance*math.cos(self.theta+half)
        self.y += advance*math.sin(self.theta+half)
        self.theta = angle(self.theta+2*half)
        return abs(velocity)


def first_event(run, *kinds):
    return next((e["t_s"] for e in run["events"] if e["kind"] in kinds), None)


def reference(data, run, step):
    nominal = [CurveChain(data["geometry"]["nominal"][name]) for name in NAMES]
    final = [CurveChain(path) for path in run["paths"]]
    offer = first_event(run, "offer")
    switch = first_event(run, "start_maneuver", "native_commit")
    trace = [(t, states) for t, states in run["trace"] if t >= offer-1e-8]
    require(abs(trace[0][0]-offer)<1e-8 and abs(trace[0][1][0][4])<1e-6,
            "offer must be a recorded stopped state for A")
    steps = []
    for (begin, before), (end, after) in zip(trace, trace[1:]):
        sub = round((end-begin)/step)
        require(abs(sub*step - (end-begin))<1e-8, "physical period must divide the native tick")
        chains = final if switch is not None and begin >= switch-1e-8 else nominal
        for i in range(2):
            require(xy_gap(chains[i].pose(before[i][3]),before[i])<2e-6
                    and xy_gap(chains[i].pose(after[i][3]),after[i])<2e-6,
                    f"native arc coordinate and position disagree at {begin} ({NAMES[i]})")
        for j in range(sub+1):
            coords = [a[3] + (b[3]-a[3])*j/sub for a,b in zip(before, after)]
            poses = [(*chain.pose(s), s) for chain, s in zip(chains, coords)]
            if j:
                steps.append((round(begin+j*step,9), poses))
            else:
                if not steps:
                    steps.append((begin, poses))
                else:
                    require(max(xy_gap(p,q) for p,q in zip(steps[-1][1],poses))<1e-7,
                            "discontinuous centre at path handover")
                    # Adopt the tangent of the outgoing segment for the next
                    # interval; here all traversed centreline joins are tangent.
                    require(all(abs(angle(p[2]-q[2]))<1e-3 for p,q in zip(steps[-1][1],poses)),
                            "discontinuous tangent at path handover")
    return steps, trace[0][1]


def errors(pose, ref):
    dx,dy = pose[0]-ref[0], pose[1]-ref[1]
    c,s = math.cos(ref[2]), math.sin(ref[2])
    return math.hypot(dx,dy), c*dx+s*dy, -s*dx+c*dy


def braking_enclosure(vehicle, anchor, dt, profile):
    """Bound distance of a bounded-rate emergency stop to a fixed curve point."""
    probe=replace(vehicle)
    err=xy_gap(probe.record(),anchor)
    bound=err
    while probe.left!=0 or probe.right!=0:
        speed=probe.advance((0.,0.),dt,profile)
        new_err=xy_gap(probe.record(),anchor)
        bound=max(bound,max(err,new_err)+speed*dt/2)
        err=new_err
    return bound


def next_stop_enclosure(vehicle, target, start, end, dt, profile):
    candidate=replace(vehicle)
    speed=candidate.advance(target,dt,profile)
    step_bound=max(xy_gap(vehicle.record(),start),xy_gap(candidate.record(),end))+speed*dt/2
    # Both start and end are points of the current authorised centreline.
    # After the proposed step, even a complete brake uses end as its sole witness.
    return max(step_bound,braking_enclosure(candidate,end,dt,profile))


def track(refs, initial_states, run, offset, checked, period, profile, preview=False):
    t0, initial = refs[0]
    fleet = [Plant(p[0],p[1],p[2],state[4],state[4])
             for p,state in zip(initial,initial_states)]
    fleet[0].x -= offset*math.sin(fleet[0].theta)
    fleet[0].y += offset*math.cos(fleet[0].theta)
    require(fleet[0].left == fleet[0].right == 0.0, "A did not start physically stopped")
    local = [r.record() for r in fleet]
    trace = [[t0,local,t0]]
    tolerance = profile.tracking_tolerance
    events = []
    time = t0
    refused = False
    def guard(ref_t, kind, refs_now):
        nonlocal refused
        err = [xy_gap(r.record(), p) for r,p in zip(fleet, refs_now)]
        passed = max(err) <= tolerance
        events.append({"t_s":time,"ref_t_s":ref_t,"guard":kind,"error_m":err,
                       "pose":[r.record() for r in fleet],"reference":refs_now,
                       "within":passed,"decision":"brake" if checked and not passed else "continue"})
        if checked and not passed:
            refused = True

    guard(t0, "stopped_reference", initial)
    entry_failed = refused
    if preview:
        initial_braking = [braking_enclosure(r,p,period,profile) for r,p in zip(fleet,initial)]
        require(max(initial_braking)<=tolerance,"initial state lacks a certified stop")
    joins = first_event(run,"finish_maneuver","native_rejoin_sample")
    switch = first_event(run,"start_maneuver","native_commit")
    mins = xy_gap(*local)-2*profile.radius
    phase_max = [xy_gap(p,r) for p,r in zip(local,initial)]
    tube_upper = list(phase_max)
    cross_max = [abs(errors(p,r)[2]) for p,r in zip(local,initial)]
    peak_a = {"pose":local[0],"t_s":t0,"ref_t_s":t0}
    last_ref_t, last_poses = refs[-1]
    goals = [p[:2] for p in last_poses]
    # Reference time pauses on a measured rejoin or on a refused command.
    # This leaves the existing permissions in force while the wheels brake.
    def step(real_reference_time, pa, pb, targets):
        nonlocal mins, time, peak_a
        old = [r.record() for r in fleet]
        speeds = [r.advance(target,period,profile) for r,target in zip(fleet,targets)]
        time=round(time+period,9)
        new=[r.record() for r in fleet]
        trace.append([time,new,real_reference_time])
        endpoint_gap = min(xy_gap(*old),xy_gap(*new))-2*profile.radius
        mins = min(mins,endpoint_gap - sum(speeds)*period/2)
        if not refused:
            for i in range(2):
                e,_,cross = errors(new[i],pb[i])
                if i==0 and e>phase_max[i]:
                    peak_a={"pose":new[i],"t_s":time,"ref_t_s":real_reference_time}
                phase_max[i]=max(phase_max[i],e)
                cross_max[i]=max(cross_max[i],abs(cross))
                # Both timed references lie on the authorised arc for this
                # substep. Each physical pose is within half its arc length of
                # the nearer-in-time physical endpoint.
                tube_upper[i] = max(tube_upper[i],
                    max(xy_gap(old[i],pa[i]),e) + speeds[i]*period/2)

    def wheel_stopped(vehicle):
        return vehicle.left==vehicle.right==0.0

    finish_at_rest = run["policy"] in {"fixed","native_matched_stops"}
    extend = [(round(last_ref_t+i*period,9),last_poses) for i in range(1,round(2/period)+1)]
    points = refs+extend
    for (ta,pa),(tb,pb) in zip(points,points[1:]):
        if ta==switch and not refused:
            guard(ta,"install_bypass",pa)
        if ta==joins and not refused:
            if checked and finish_at_rest and not wheel_stopped(fleet[0]):
                guard(ta,"waiting_for_standstill",pa)
                while not refused and not wheel_stopped(fleet[0]):
                    step(ta,pa,pa,[(0.,0.)]*2)
                    if any(xy_gap(r.record(),p)>tolerance for r,p in zip(fleet,pa)):
                        guard(ta,"waiting_tube",pa)
            if not refused:
                guard(ta,"reconnect" if finish_at_rest else "rejoin_passage",pa)
        if checked and not refused:
            if any(xy_gap(r.record(),p)>tolerance+1e-12 for r,p in zip(fleet,pa)):
                guard(ta,"running_tube",pa)
        targets=[r.follow(a,b,max(0.,b[3]-a[3]),period) for r,a,b in zip(fleet,pa,pb)]
        if preview and not refused:
            forecast = [next_stop_enclosure(r,u,a,b,period,profile)
                        for r,u,a,b in zip(fleet,targets,pa,pb)]
            if max(forecast)>tolerance:
                available = [braking_enclosure(r,a,period,profile) for r,a in zip(fleet,pa)]
                require(max(available)<=tolerance, "previous certified stop lost")
                events.append({"t_s":time,"ref_t_s":ta,"guard":"predictive_stop",
                               "pose":[r.record() for r in fleet],"reference":pa,
                               "error_m":[xy_gap(r.record(),p) for r,p in zip(fleet,pa)],
                               "next_step_and_brake_bounds_m":forecast,
                               "current_brake_bounds_m":available,"decision":"brake"})
                for i in range(2):
                    tube_upper[i] = max(tube_upper[i],available[i])
                refused=True
        if refused:
            # No further supervisor command is played, including future grants.
            # Only bounded braking of the current wheel velocities remains.
            while any(not wheel_stopped(r) for r in fleet):
                step(ta,pa,pa,[(0.,0.)]*2)
            break
        step(tb,pa,pb,targets)
        if tb>=last_ref_t and all(wheel_stopped(r) for r in fleet):
            break
    last_t, stopped, ref_end = trace[-1]
    goal_errors = [xy_gap(p,g) for p,g in zip(stopped,goals)]
    require(all(wheel_stopped(r) for r in fleet), "physical run ended before the plant stopped")
    if entry_failed:
        # B's original path is straight and it was aligned with it at the
        # shared snapshot. Its retained distance permission includes braking.
        require(xy_gap(stopped[1],local[1]) <= initial_states[1][5]-initial_states[1][3]+1e-9,
                "braking would exceed B's existing distance permission")
    return {"policy":run["policy"],"native_dt_s":run["dt_s"],"dt_s":period,
            "initial_offset_m":offset,"physical_monitor":checked,"braking_preview":preview,"guards":events,
            "yaw_cap_rad_s":profile.max_angular_speed,"peak_phase_error_A":peak_a,
            "status":"guarded_stop" if refused else "completed_reference",
            "stopped_at_s":last_t,"reference_end_s":last_ref_t,"last_ref_clock":ref_end,
            "goal_errors_m":goal_errors,"at_goal_5mm":[e<=GOAL_TOLERANCE for e in goal_errors],
            "clearance_lower_m":mins,"phase_error_max_m":phase_max,
            "cross_error_max_m":cross_max,"tube_distance_upper_m":tube_upper,
            "entry_brake_B_distance_m":xy_gap(stopped[1],local[1]) if entry_failed else None,
            "entry_brake_B_room_m":initial_states[1][5]-initial_states[1][3] if entry_failed else None,
            "trace":trace}


def distance_interval(point, pieces):
    """Enclose minimum point-to-curve distance using exact dyadic subdivision.

    The query point and controls are evaluated as their binary rationals. A
    control box gives a lower bound. The ends of restricted arcs give attainable
    upper bounds. Both bounds are reported outward in integer micrometres.
    """
    query = tuple(Fraction(v) for v in point[:2])
    def lower2(controls):
        return sum(max(min(dim)-q, q-max(dim), 0)**2
                   for dim,q in zip(zip(*controls),query))
    def sample2(sample):
        return sum((p-q)**2 for p,q in zip(sample,query))
    def micros(d2, upper):
        scaled = d2*10**12
        lower = math.isqrt(scaled.numerator//scaled.denominator)
        return lower+int(upper and lower*lower < scaled)
    def split_at_half(c):
        left,right=[c[0]],[c[-1]]
        while len(c)>1:
            c=tuple(tuple((u+v)/2 for u,v in zip(a,b)) for a,b in zip(c,c[1:]))
            left.append(c[0])
            right.append(c[-1])
        return tuple(left),tuple(reversed(right))
    curves = [tuple(tuple(Fraction(v) for v in p) for p in c) for c in pieces]
    queue=[(lower2(c),i,c) for i,c in enumerate(curves)]
    heapq.heapify(queue)
    serial=len(curves)
    best=min(sample2(q) for c in curves for q in (c[0],c[-1]))
    while queue:
        lo,_,c=heapq.heappop(queue)
        lower,upper=micros(min(lo,best),False),micros(best,True)
        if upper-lower<=5:
            return [min(lower,upper),upper]
        for child in split_at_half(c):
            best=min(best,sample2(child[0]),sample2(child[-1]))
            lb=lower2(child)
            if lb<=best:
                heapq.heappush(queue,(lb,serial,child))
                serial+=1
    return [micros(best,False),micros(best,True)]


def annotate(outcome, run, geometry):
    start=first_event(run,"start_maneuver","native_commit")
    finish=first_event(run,"finish_maneuver","native_rejoin_sample")
    def computed(point,ref_t):
        inside = start is not None and start <=ref_t<=finish
        pieces = geometry["maneuver"] if inside else run["paths"][0]
        return {"arc":"bypass" if inside else "whole_route",
                "distance_um":distance_interval(point,pieces)}
    peak=outcome["peak_phase_error_A"]
    peak["arc_distance"]=computed(peak["pose"],peak["ref_t_s"])
    for g in outcome["guards"]:
        if g["guard"] in {"running_tube","predictive_stop"}:
            g["arc_distance_A"]=computed(g["pose"][0],g["ref_t_s"])
            last=outcome["trace"][-1][1][0]
            g["arc_distance_A_after_braking"]=computed(last,g["ref_t_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator",type=Path)
    parser.add_argument("--source",type=Path,default=HERE/"trials.json.gz")
    parser.add_argument("--output",type=Path,default=HERE/"tracking.json.gz")
    args = parser.parse_args()
    require(subprocess.check_output(["git","-C",str(args.simulator),"rev-parse","HEAD"],
                                    text=True).strip()==REVISION, "wrong simulator revision")
    sys.path.insert(0,str(args.simulator.resolve()))
    from control.RobotProfile import load_profile
    profile = load_profile("turtlebot4")
    with gzip.open(args.source,"rt") as source:
        ideal = json.load(source)
    runs,reference_records = [],[]
    for run in ideal["runs"]:
        if run["policy"] not in {"native_stock","native_offered","native_matched_stops","fixed"}:
            continue
        for period in FINE_STEPS:
            if abs(round(run["dt_s"]/period)*period-run["dt_s"])>1e-8:
                continue
            refs,states = reference(ideal,run,period)
            reference_records.append({"policy":run["policy"],"native_dt_s":run["dt_s"],
                                      "dt_s":period,"reference":refs})
            trials = [(offset,profile.max_angular_speed,monitor)
                      for offset,monitor in [(0.,True),(.025,True),(.075,True),(.075,False)]]
            trials.extend((.025,yaw,monitor) for yaw,monitor in [(.35,True),(.30,True),(.30,False)])
            cases=[(*item,False) for item in trials]
            cases.extend((.025,yaw,True,True) for yaw in [.30,.35,profile.max_angular_speed])
            for offset,yaw,checked,preview in cases:
                authority = replace(profile,max_angular_speed=yaw)
                outcome = track(refs,states,run,offset,checked,period,authority,preview)
                annotate(outcome,run,ideal["geometry"])
                runs.append(outcome)
                print(run["policy"],run["dt_s"],period,offset,yaw,checked,preview,outcome["status"],
                      *[round(v,5) for v in outcome["phase_error_max_m"]],outcome["goal_errors_m"],
                      round(outcome["clearance_lower_m"],5),round(outcome["stopped_at_s"],5))
    result={"revision":REVISION,"model":"wheel-limited unicycle with Kanayama pose feedback",
            "gains":[KX,KY,KTH],"local_pose_columns":["x_m","y_m","theta_rad","left_m_s","right_m_s"],
            "reference_columns":["x_m","y_m","theta_rad","arc_m"],
            "wheel_track_m":profile.wheel_separation,"wheel_speed_limit_m_s":profile.max_wheel_speed,
            "yaw_limit_rad_s":profile.max_angular_speed,"wheel_rate_limit_m_s2":profile.max_acceleration,
            "radius_m":profile.radius,"tracking_allowance_m":profile.tracking_tolerance,
            "goal_tolerance_m":GOAL_TOLERANCE,"references":reference_records,"runs":runs}
    payload = json.dumps(result,allow_nan=False,separators=(",",":")).encode()
    args.output.write_bytes(gzip.compress(payload,compresslevel=7,mtime=0))


if __name__=="__main__":
    main()
