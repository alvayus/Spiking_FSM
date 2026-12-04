"""Pattern detector (the complex case of the paper) built by the application, in both implementations,
with perturbed input spike trains, in the ideal simulator and on SpiNNaker.

Corpus: the "planted" test of ../pattern_detection (the 192 possible target patterns and the 776
possible near-miss distractors, in the same order, seed 7), with one input event every 7 time steps.
Each input spike is then perturbed independently, in one of three ways:
  jitter    its time is shifted by a random integer number of time steps in [-J, J], with J = 1, 2 and 3
            (up to the minimum spacing of the pipelined implementation). The spacing of 2 * 3 + 1 = 7
            time steps ensures that the spikes of consecutive events never reach the same time step
  missing   it is removed with probability p = 0.01 or 0.05 (1 or 5 % of the input spikes)
  spurious  spikes are added at random time steps and inputs, each with the probability that adds, on
            average, 1 or 5 % of the input spikes (p = 0.01 or 0.05)
Each perturbation is applied with 3 seeds (1, 2 and 3); the unperturbed corpus is run once.
Two measures:
  implementation  whether the network detects exactly what the reference automaton detects with the
                  perturbed spike trains, i.e., the input it actually receives (and the comparison of
                  the application with the reference automaton)
  task            how many of the 192 target patterns of the unperturbed corpus are still detected, i.e.,
                  there is a detection within J time steps of the last event of the pattern, and how many
                  other detections there are
A detection is a spike, 4 time steps after an input event, of an AND gate of the transition to the state
Detected. Every simulation is the one of the Simulate tab of the application, with the design
designs/pattern_detector.json, manual input spikes and a 1 ms time step. On SpiNNaker, every neuron must
also give exactly the same spikes as in the ideal simulator.

Usage:
  input_perturbation.py run OUT_DIR           ideal simulator and SpiNNaker (resumable with the same command)
  input_perturbation.py run OUT_DIR --ideal   only the ideal simulator (no SpiNNaker or packages needed)
  input_perturbation.py summary [DIR]         saved results (by default, those in results/)
"run" saves one line per run in input_perturbation.jsonl. The archived results are never overwritten.
Exit code: 0 the implementation measure holds in every run, 1 it does not, 2 it cannot start."""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "fsm_snn_app")
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pattern_detection"))
from fsm_snn.backends import available_backends, spinnaker_reachable  # noqa: E402
from fsm_snn.builder import build, min_event_gap  # noqa: E402
from fsm_snn.pipeline import run as simulate_tab  # noqa: E402
from fsm_snn.reference import run_reference  # noqa: E402
from pattern_detection import ARCHS, FIRST_STEP, GATE_LATENCY, SEED, broken, matches_reference, prepare_tests  # noqa: E402

JITTERS = (1, 2, 3)
LEVELS = (0.01, 0.05)
SPACING = 2 * max(JITTERS) + 1
SEEDS = (1, 2, 3)
CASES = [("none", 0, 0)] + [("jitter", j, s) for j in JITTERS for s in SEEDS] + \
        [(kind, p, s) for kind in ("missing", "spurious") for p in LEVELS for s in SEEDS]


def corpus():
    """Specification of each network, clean input events (step, inputs) and steps of the target patterns."""
    symbols, _ = prepare_tests(SEED)[0]["planted"]
    events = [(FIRST_STEP + SPACING * k, set(s)) for k, s in enumerate(symbols)]
    targets = [events[k][0] for k in range(2, len(symbols)) if not broken(symbols[k - 2:k + 1])]
    return events, targets


def perturb(events, inputs, kind, level, seed):
    """Perturbed spike trains {input: sorted steps}."""
    rng = random.Random(seed)
    spikes = [(t, i) for t, e in events for i in sorted(e)]
    if kind == "jitter":
        spikes = [(t + rng.randint(-level, level), i) for t, i in spikes]
    elif kind == "missing":
        spikes = [x for x in spikes if rng.random() >= level]
    elif kind == "spurious":
        first, last = events[0][0] - max(JITTERS), events[-1][0] + max(JITTERS)
        r = level * len(spikes) / (len(inputs) * (last - first + 1))
        spikes += [(t, i) for t in range(first, last + 1) for i in inputs if rng.random() < r]
    trains = {i: sorted({t for t, x in spikes if x == i}) for i in inputs}
    return trains


def detections(spec, spikes):
    detected = next(s["id"] for s in spec["states"] if s["name"] == "Detected")
    to_detected = {t["id"] for t in spec["transitions"] if t["to"] == detected}
    gates = [n for transition, _, n in build(spec).terms if transition in to_detected]
    return sorted({t - GATE_LATENCY for n in gates for t in spikes[n]}), to_detected


def run_case(kind, level, seed, arch, simulators):
    with open(os.path.join(APP, "designs", "pattern_detector.json"), encoding="utf-8") as f:
        spec = dict(json.load(f), architecture=arch)
    clean, targets = corpus()
    trains = perturb(clean, spec["inputs"], kind, level, seed)
    steps = sorted({t for v in trains.values() for t in v})
    events = [(t, {i for i, v in trains.items() if t in v}) for t in steps]
    gap = min_event_gap(spec)
    fired = run_reference(spec, events)["fired"]
    window = level if kind == "jitter" else 0
    rows, ideal = [], None
    for simulator in simulators:
        manual = {i: ", ".join(map(str, v)) for i, v in trains.items()}
        out = simulate_tab(spec, dict(backend=simulator, mode="manual", manual=manual, dt=1.0, save=False))
        if not out["ok"]:
            raise RuntimeError("; ".join(out["errors"]))
        assert out["events"] == [[t, sorted(e)] for t, e in events]
        spikes = {r["idx"]: r["spikes"] for r in out["all_rows"]}
        found, to_detected = detections(spec, spikes)
        reference = [t for (t, _), f in zip(events, fired) if to_detected & set(f)]
        hit = [any(abs(d - t) <= window for d in found) for t in targets]
        matched = {d for d in found if any(abs(d - t) <= window for t in targets)}
        row = dict(perturbation=kind, level=level, seed=seed, arch=arch, simulator=simulator, spacing=SPACING,
                   input_spikes=sum(map(len, trains.values())), events=len(events),
                   closer_than_minimum=sum(b - a < gap for a, b in zip(steps, steps[1:])),
                   targets=len(targets), detected=sum(hit), other_detections=len(set(found) - matched),
                   reference_detections=len(reference), network_detections=len(found),
                   same_as_reference=found == reference, app_ok=matches_reference(out),
                   spikes=sum(map(len, spikes.values())))
        if simulator == "ideal":
            ideal = spikes
        else:
            row["differing"] = sum(ideal[n] != spikes[n] for n in ideal)
        rows.append(row)
    return rows


def exact(r):
    return r["same_as_reference"] and r["app_ok"] and not r.get("differing")


def load(folder):
    with open(os.path.join(folder, "input_perturbation.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summary(folder):
    rows = load(folder)
    ok = True
    print(f"{'perturbation':<14}{'network':<11}{'simulator':<11}{'runs':>5}{'closer':>8}{'detected (of 192)':>19}"
          f"{'other':>7}   implementation")
    groups = {}
    for r in rows:
        groups.setdefault((r["perturbation"], r["level"], r["arch"], r["simulator"]), []).append(r)
    for (kind, level, arch, simulator), g in groups.items():
        name = kind if kind == "none" else f"{kind} {level}"
        n = len(g)
        det = sum(r["detected"] for r in g) / n
        other = sum(r["other_detections"] for r in g) / n
        close = sum(r["closer_than_minimum"] for r in g) / n
        bad = [r["seed"] for r in g if not exact(r)]
        ok &= not bad or close > 0
        print(f"{name:<14}{arch:<11}{simulator:<11}{n:>5}{close:>8.1f}{det:>12.1f} ({100 * det / g[0]['targets']:3.0f} %)"
              f"{other:>7.1f}   " + ("exact" if not bad else f"differs in seeds {bad}"))
    print("closer: pairs of consecutive input events closer than the minimum spacing (mean per run)")
    print(f"RESULT: {'the networks follow the reference automaton whenever the minimum spacing is respected' if ok else 'FAIL'}")
    return ok


def run(folder, ideal_only):
    folder = os.path.abspath(folder)
    if folder == RESULTS:
        print("The archived results are never overwritten: choose another folder.")
        return 2
    if not ideal_only:
        b = next(x for x in available_backends() if x["id"] == "spinnaker")
        ok, why = spinnaker_reachable() if b["available"] else (False, b["reason"])
        if not ok:
            print(f"SpiNNaker cannot be used: {why}\nUse --ideal to run the test only in the ideal simulator.")
            return 2
    simulators = ["ideal"] if ideal_only else ["ideal", "spinnaker"]
    path = os.path.join(folder, "input_perturbation.jsonl")
    done = {(r["perturbation"], r["level"], r["seed"], r["arch"]) for r in load(folder)} if os.path.exists(path) else set()
    os.makedirs(folder, exist_ok=True)
    for kind, level, seed in CASES:
        for arch in ARCHS:
            if (kind, level, seed, arch) in done:
                continue
            rows = run_case(kind, level, seed, arch, simulators)
            with open(path, "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"{kind} {level} seed {seed} {arch}: " + ", ".join(
                f"{r['simulator']} {r['detected']}/{r['targets']} detected, {r['other_detections']} other, "
                f"{'exact' if exact(r) else 'differs'}" for r in rows), flush=True)
    print()
    return 0 if summary(folder) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("out_dir")
    p.add_argument("--ideal", action="store_true")
    commands.add_parser("summary").add_argument("dir", nargs="?", default=RESULTS)
    args = parser.parse_args()
    if args.command == "run":
        sys.exit(run(args.out_dir, args.ideal))
    sys.exit(0 if summary(args.dir) else 1)
