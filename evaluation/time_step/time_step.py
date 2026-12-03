"""Behavior of the networks built by the application for the two test cases of the paper with different
simulation time steps, in both implementations (pipelined and parallel), on SpiNNaker.

Tests:
  simple    design simple_FSM.json, 64 time steps: 0.1 to 1 ms in increments of 0.1 ms, 2 to 10 ms in
            increments of 1 ms and 12 to 100 ms in increments of 2 ms. 40 random input events (seed 2,
            each input spikes in an event with probability 0.5), with a random spacing from the minimum
            of each implementation (3 time steps in the pipelined one, 1 in the parallel one) to 5 steps
  complex   design pattern_detector.json, 9 time steps: 0.1, 0.2, 0.5, 1, 2, 5, 10, 50 and 100 ms. 120
            input events at exactly the minimum spacing. Every 8 events, the target pattern
            A > (C or D) > (B and C) is planted, half of the times overlapping with the next one (A is
            added to its second event); the other events are random (seed 4)
The input events are the same for every time step, counted in time steps. Every simulation is the one of
the Simulate tab of the application, with manual input spikes (ms) and the time step of the test; the
application scales the time constants and the membrane capacitance with the time step. A run passes if
the application finds no difference with the reference automaton and, on SpiNNaker, every neuron gives
exactly the same spikes, in time steps, as in the ideal simulator. In the complex case, a detection is a
spike of an AND gate of the transition to the state Detected, 4 time steps after the last event of the
pattern, and the detections must be those of the reference automaton.

Usage:
  time_step.py run OUT_DIR [MAX_RUNS]   ideal simulator and SpiNNaker (resumable with the same command)
  time_step.py run OUT_DIR --ideal      only the ideal simulator (no SpiNNaker or packages needed)
  time_step.py summary [DIR]            show saved results (by default, those in results/)
"run" saves one line per run in time_step.jsonl. The archived results are never overwritten.
Exit code: 0 all the runs pass, 1 some run fails, 2 it cannot start."""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "fsm_snn_app")
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, APP)
from fsm_snn.backends import available_backends, spinnaker_reachable  # noqa: E402
from fsm_snn.builder import build, min_event_gap  # noqa: E402
from fsm_snn.inputs import generate, trains_from_events  # noqa: E402
from fsm_snn.pipeline import run as simulate_tab  # noqa: E402
from fsm_snn.reference import run_reference  # noqa: E402

ARCHS = ("pipelined", "parallel")
SIMPLE_DT = ([round(0.1 * k, 1) for k in range(1, 11)] + [float(x) for x in range(2, 11)]
             + [float(x) for x in range(12, 101, 2)])
COMPLEX_DT = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0]
GATE_LATENCY = 4


def design(name, arch):
    with open(os.path.join(APP, "designs", name + ".json"), encoding="utf-8") as f:
        return dict(json.load(f), architecture=arch)


def simple_inputs(spec):
    inp = generate(spec, mode="random", n_events=40, min_gap=min_event_gap(spec), max_gap=5, p_input=0.5, seed=2)
    return inp["events"], inp["trains"]


def complex_inputs(spec):
    gap, rng, symbols = min_event_gap(spec), random.Random(4), []
    while len(symbols) < 120:
        if len(symbols) % 8 == 0:
            symbols += [{"A"}, {rng.choice("CD")}, {"B", "C"}]
            if rng.random() < 0.5:                          # overlapping with the next pattern
                symbols[-2] = symbols[-2] | {"A"}
        else:
            symbols.append({i for i in "ABCD" if rng.random() < 0.4} or {rng.choice("ABCD")})
    events = [(10 + gap * k, e) for k, e in enumerate(symbols)]
    return events, trains_from_events(spec["inputs"], events)


def cases():
    """(test, network, time step, specification, input events, input spike trains in time steps)."""
    for test, name, dts, inputs in (("simple", "simple_FSM", SIMPLE_DT, simple_inputs),
                                    ("complex", "pattern_detector", COMPLEX_DT, complex_inputs)):
        for arch in ARCHS:
            spec = design(name, arch)
            events, trains = inputs(spec)
            for dt in dts:
                yield test, arch, dt, spec, events, trains


def manual_ms(trains, dt):
    """Spike times (ms) of each input, as typed in the Simulate tab."""
    return {i: ", ".join(repr(round(t * dt, 6)) for t in v) for i, v in trains.items()}


def matches_reference(out):
    m = out["metrics"]
    rows = all(r["spikes"] == r["expected"] for r in out["rows"] if r.get("expected") is not None)
    return bool(m["state_agreement"] == 1 and m["final_state_ok"] is not False and m["fp"] == m["fn"] == 0 and rows)


def detections(spec, events, spikes):
    """Events detected by the network and by the reference automaton (complex case)."""
    detected = next(s["id"] for s in spec["states"] if s["name"] == "Detected")
    to_detected = {t["id"] for t in spec["transitions"] if t["to"] == detected}
    gates = [n for transition, _, n in build(spec).terms if transition in to_detected]
    event_at = {t: k for k, (t, _) in enumerate(events)}
    found = {event_at.get(t - GATE_LATENCY, f"step {t}") for n in gates for t in spikes[n]}
    fired = run_reference(spec, events)["fired"]
    expected = {k for k, f in enumerate(fired) if to_detected & set(f)}
    return found, expected


def run_case(test, arch, dt, spec, events, trains, simulators):
    rows, ideal = [], None
    for simulator in simulators:
        out = simulate_tab(spec, dict(backend=simulator, mode="manual", manual=manual_ms(trains, dt), dt=dt, save=False))
        if not out["ok"]:
            raise RuntimeError("; ".join(out["errors"]))
        spikes = {r["idx"]: r["spikes"] for r in out["all_rows"]}
        row = dict(test=test, arch=arch, dt=dt, simulator=simulator, events=len(out["events"]), steps=out["duration"],
                   neurons=len(spikes), spikes=sum(map(len, spikes.values())), reference_ok=matches_reference(out))
        if test == "complex":
            found, expected = detections(spec, events, spikes)
            row.update(expected_detections=len(expected), detections=len(found & expected),
                       false_detections=len(found - expected))
        if simulator == "ideal":
            ideal = spikes
        else:
            row["differing"] = sum(ideal[n] != spikes[n] for n in ideal)
        rows.append(row)
    return rows


def passes(r):
    ok = r["reference_ok"] and not r.get("differing")
    return ok and r.get("detections", 0) == r.get("expected_detections", 0) and not r.get("false_detections")


def load(folder):
    with open(os.path.join(folder, "time_step.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summary(folder):
    rows = load(folder)
    for test in ("simple", "complex"):
        for arch in ARCHS:
            for simulator in ("ideal", "spinnaker"):
                s = [r for r in rows if (r["test"], r["arch"], r["simulator"]) == (test, arch, simulator)]
                if not s:
                    continue
                bad = [r["dt"] for r in s if not passes(r)]
                extra = (f", {s[0]['expected_detections']} expected detections, all obtained in every run"
                         if test == "complex" and not bad else "")
                print(f"{test:<8} {arch:<10} {simulator:<10} {len(s):>3} time steps from {min(r['dt'] for r in s)} to "
                      f"{max(r['dt'] for r in s)} ms, {s[0]['events']} events: "
                      + (f"FAIL with {bad}" if bad else "all pass" + extra))
    bad = sum(not passes(r) for r in rows)
    print(f"RESULT: {f'{bad} of {len(rows)} runs FAIL' if bad else f'all {len(rows)} runs pass'}")
    return not bad


def run(folder, ideal_only, max_runs):
    folder = os.path.abspath(folder)
    if os.path.abspath(folder) == RESULTS:
        print("The archived results are never overwritten: choose another folder.")
        return 2
    if not ideal_only:
        b = next(x for x in available_backends() if x["id"] == "spinnaker")
        ok, why = spinnaker_reachable() if b["available"] else (False, b["reason"])
        if not ok:
            print(f"SpiNNaker cannot be used: {why}\nUse --ideal to run the test only in the ideal simulator.")
            return 2
    simulators = ["ideal"] if ideal_only else ["ideal", "spinnaker"]
    path = os.path.join(folder, "time_step.jsonl")
    done = {(r["test"], r["arch"], r["dt"]) for r in load(folder)} if os.path.exists(path) else set()
    os.makedirs(folder, exist_ok=True)
    n = 0
    for test, arch, dt, spec, events, trains in cases():
        if (test, arch, dt) in done or n >= max_runs:
            continue
        rows = run_case(test, arch, dt, spec, events, trains, simulators)
        with open(path, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{test} {arch} dt = {dt} ms: " + ", ".join(f"{r['simulator']} {'pass' if passes(r) else 'FAIL'}" for r in rows),
              flush=True)
        n += 1
    print()
    return 0 if summary(folder) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("out_dir")
    p.add_argument("max_runs", nargs="?", type=int, default=10 ** 9)
    p.add_argument("--ideal", action="store_true")
    commands.add_parser("summary").add_argument("dir", nargs="?", default=RESULTS)
    args = parser.parse_args()
    if args.command == "run":
        sys.exit(run(args.out_dir, args.ideal, args.max_runs))
    sys.exit(0 if summary(args.dir) else 1)
