"""Detection performance of the pattern detector (the complex case of the paper) built by the application,
in both implementations, in the ideal simulator and on SpiNNaker.

Target pattern: three consecutive input events, A > (C or D, without B) > (B and C).
Tests, with the input events at exactly the minimum spacing of each implementation:
  planted     the 192 possible target patterns and the 776 possible near-miss distractors, i.e., the
              sequences of three input symbols that break exactly one of the five conditions of the
              pattern, each exactly once and in random order. An event with only B separates them, so
              no other pattern can be formed
  sequences   the 15^3 = 3375 possible sequences of three input symbols, each exactly once and
              overlapping (De Bruijn sequence)
A detection is a spike, 4 time steps after the last event of the pattern, of an AND gate of the
transition to the state Detected. Every simulation is the one of the Simulate tab of the application,
with the design designs/pattern_detector.json, manual input spikes and a 1 ms time step. A test passes
if all the target patterns are detected, there are no other detections, the comparison of the
application with the reference automaton finds no differences and, on SpiNNaker, every neuron gives
the same spikes as in the ideal simulator.

Usage:
  pattern_detection.py run OUT_DIR           test in the ideal simulator and on SpiNNaker
  pattern_detection.py run OUT_DIR --ideal   test only in the ideal simulator: it needs neither
                                             SpiNNaker nor any package (Python 3.9 or later)
  pattern_detection.py summary [DIR]         show saved results (by default, those in results/)
  pattern_detection.py inputs TEST NETWORK   print the spike times (ms) of each input, to repeat a test
                                             in the Simulate tab (TEST: planted or sequences;
                                             NETWORK: pipelined or parallel)
Option of "run" and "inputs": --seed N changes the order of "planted" (default: 7, used in results/).
"run" saves results.json (every test) and planted.csv (the 968 sequences of "planted" and whether
each one was detected). Existing results are never overwritten. Only "run" without --ideal uses
SpiNNaker; before starting, it checks PyNN and the board.
Exit code: 0 all the tests pass, 1 some test fails, 2 it cannot start."""
import argparse
import csv
import itertools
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
from fsm_snn.inputs import trains_from_events  # noqa: E402
from fsm_snn.pipeline import run as simulate_tab  # noqa: E402
from fsm_snn.reference import run_reference  # noqa: E402

SEED = 7
ARCHS = ("pipelined", "parallel")
SYMBOLS = ["".join(c) for n in range(1, 5) for c in itertools.combinations("ABCD", n)]
# conditions of the pattern, by the name of the distractors that break them
CONDITIONS = {
    "no A in the first event": lambda x, y, z: "A" in x,
    "B in the second event": lambda x, y, z: "B" not in y,
    "no C or D in the second event": lambda x, y, z: "C" in y or "D" in y,
    "no B in the third event": lambda x, y, z: "B" in z,
    "no C in the third event": lambda x, y, z: "C" in z,
}
FIRST_STEP, GATE_LATENCY = 10, 4


def broken(sequence):
    """Conditions of the pattern that a sequence of three symbols does not meet."""
    return [name for name, holds in CONDITIONS.items() if not holds(*sequence)]


def planted_sequences(seed):
    """All the target patterns and near-miss distractors, as (type, sequence), in random order."""
    out = [((broken(q) or ["target"])[0], q) for q in itertools.product(SYMBOLS, repeat=3) if len(broken(q)) <= 1]
    random.Random(seed).shuffle(out)
    return out


def de_bruijn(k, n):
    """Cyclic sequence of k**n symbols (0 to k - 1) with every sequence of n symbols exactly once."""
    a, out = [0] * k * n, []

    def extend(t, p):
        if t > n:
            if n % p == 0:
                out.extend(a[1:p + 1])
            return
        a[t] = a[t - p]
        extend(t + 1, p)
        for j in range(a[t - p] + 1, k):
            a[t] = j
            extend(t + 1, t)
    extend(1, 1)
    return out


def prepare_tests(seed):
    """{test: (input symbols, indices of the last event of the sequences tested)} and the planted ones."""
    planted = planted_sequences(seed)
    symbols, last = [], []
    for k, (_, sequence) in enumerate(planted):
        symbols += (["B"] if k else []) + list(sequence)
        last.append(len(symbols) - 1)
    cycle = de_bruijn(len(SYMBOLS), 3)
    every = [SYMBOLS[i] for i in cycle + cycle[:2]]
    assert len({tuple(every[k - 2:k + 1]) for k in range(2, len(every))}) == len(every) - 2 == len(SYMBOLS) ** 3
    return {"planted": (symbols, last), "sequences": (every, list(range(2, len(every))))}, planted


def prepare_inputs(symbols, arch):
    """Specification, input events (step, inputs) and manual spike times (ms), as typed in the application."""
    with open(os.path.join(APP, "designs", "pattern_detector.json"), encoding="utf-8") as f:
        spec = dict(json.load(f), architecture=arch)
    gap = min_event_gap(spec)
    events = [(FIRST_STEP + gap * k, set(s)) for k, s in enumerate(symbols)]
    manual = {i: ", ".join(map(str, t)) for i, t in trains_from_events(spec["inputs"], events).items()}
    return spec, events, manual


def matches_reference(out):
    """Comparison with the reference automaton made by the application: active states after each event,
    final state and spikes of every signal of the Simulate tab."""
    m = out["metrics"]
    rows = all(r["spikes"] == r["expected"] for r in out["rows"] if r.get("expected") is not None)
    return bool(m["state_agreement"] == 1 and m["final_state_ok"] is True and rows)


def run_test(test, symbols, last, arch, simulators):
    """Result of one test for each simulator, and the events detected by each one."""
    spec, events, manual = prepare_inputs(symbols, arch)
    detected_state = next(s["id"] for s in spec["states"] if s["name"] == "Detected")
    to_detected = {t["id"] for t in spec["transitions"] if t["to"] == detected_state}
    net = build(spec)
    gates = [neuron for transition, _, neuron in net.terms if transition in to_detected]
    event_at = {t: k for k, (t, _) in enumerate(events)}
    # the target patterns, from the conditions and, independently, from the reference automaton
    targets = {k for k in range(2, len(symbols)) if not broken(symbols[k - 2:k + 1])}
    fired = run_reference(spec, events)["fired"]
    reference = {k for k, f in enumerate(fired) if to_detected & set(f)}
    rows, found, ideal = [], {}, None
    for simulator in simulators:
        out = simulate_tab(spec, dict(backend=simulator, mode="manual", manual=manual, dt=1.0, save=False))
        if not out["ok"]:
            raise RuntimeError("; ".join(out["errors"]))
        assert out["events"] == [[t, sorted(e)] for t, e in events]
        spikes = {r["idx"]: r["spikes"] for r in out["all_rows"]}
        times = {t - GATE_LATENCY for n in gates for t in spikes[n]}
        # a spike that does not match any event is a false positive too
        detections = {event_at.get(t, f"step {t}") for t in times}
        row = dict(test=test, arch=arch, simulator=simulator, events=len(events), spacing=min_event_gap(spec),
                   steps=out["duration"], sequences=len(last), targets=len(targets),
                   TP=len(targets & detections), FP=len(detections - targets), FN=len(targets - detections),
                   rejected=len(set(last) - targets - detections), reference_ok=reference == targets,
                   app_ok=matches_reference(out), spikes=sum(map(len, spikes.values())))
        if simulator == "ideal":
            ideal = spikes
        else:
            row["differing"] = sum(ideal[n] != spikes[n] for n in ideal)
        rows.append(row)
        found[simulator] = detections
    return rows, found


def passes(r):
    ok = r["reference_ok"] and r["app_ok"] and r["TP"] == r["targets"]
    return ok and not (r["FP"] or r["FN"] or r.get("differing"))


def summary(folder):
    """Print the saved results; returns True if all the tests pass."""
    with open(os.path.join(folder, "results.json"), encoding="utf-8") as f:
        saved = json.load(f)
    rows = saved["results"]
    if not any(r["simulator"] == "spinnaker" for r in rows):
        print("Only the ideal simulator (SpiNNaker not run)")
    print(f"Seed of the order of the planted sequences: {saved['seed']}")
    print(f"{'test':<12}{'network':<11}{'simulator':<11}{'events':>7}{'sequences':>11}{'targets':>9}"
          f"{'TP':>6}{'FP':>5}{'FN':>5}{'rejected':>10}")
    for r in rows:
        print(f"{r['test']:<12}{r['arch']:<11}{r['simulator']:<11}{r['events']:>7}{r['sequences']:>11}"
              f"{r['targets']:>9}{r['TP']:>6}{r['FP']:>5}{r['FN']:>5}{r['rejected']:>10}"
              + ("" if passes(r) else "   FAIL")
              + (f"   ({r['differing']} neurons differ from the ideal simulator)" if r.get("differing") else ""))
    bad = sum(not passes(r) for r in rows)
    print(f"RESULT: {f'{bad} of {len(rows)} tests FAIL' if bad else f'all {len(rows)} tests pass'}")
    return not bad


def run(folder, seed, ideal_only):
    folder = os.path.abspath(folder)
    if any(os.path.exists(os.path.join(folder, f)) for f in ("results.json", "planted.csv")):
        print("That folder already has results, which are never overwritten: choose another one.")
        return 2
    if not ideal_only:
        b = next(x for x in available_backends() if x["id"] == "spinnaker")
        ok, why = spinnaker_reachable() if b["available"] else (False, b["reason"])
        if not ok:
            print(f"SpiNNaker cannot be used: {why}")
            print("Use --ideal to run the test only in the ideal simulator.")
            return 2
    simulators = ["ideal"] if ideal_only else ["ideal", "spinnaker"]
    tests, planted = prepare_tests(seed)
    rows, columns = [], {}
    for test, (symbols, last) in tests.items():
        for arch in ARCHS:
            new, found = run_test(test, symbols, last, arch, simulators)
            rows += new
            if test == "planted":
                for simulator in simulators:
                    columns[f"{arch}_{simulator}"] = [int(k in found[simulator]) for k in last]
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(seed=seed, results=rows), f, indent=1)
        f.write("\n")
    with open(os.path.join(folder, "planted.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["number", "type", "event_1", "event_2", "event_3"] + [f"detected_{c}" for c in columns])
        for k, (kind, sequence) in enumerate(planted):
            w.writerow([k + 1, kind, *sequence] + [c[k] for c in columns.values()])
    print()
    return 0 if summary(folder) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("out_dir")
    p.add_argument("--ideal", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    p = commands.add_parser("inputs")
    p.add_argument("test", choices=["planted", "sequences"])
    p.add_argument("network", choices=ARCHS)
    p.add_argument("--seed", type=int, default=SEED)
    commands.add_parser("summary").add_argument("dir", nargs="?", default=RESULTS)
    args = parser.parse_args()
    if args.command == "run":
        sys.exit(run(args.out_dir, args.seed, args.ideal))
    if args.command == "inputs":
        for name, times in prepare_inputs(prepare_tests(args.seed)[0][args.test][0], args.network)[2].items():
            print(f"{name}: {times}\n")
        sys.exit(0)
    sys.exit(0 if summary(args.dir) else 1)
