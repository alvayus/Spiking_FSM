"""Synaptic events and theoretical dynamic energy and power on Dynap-SE of the networks built by the
application for the two test cases of the paper, in both implementations (pipelined and parallel), with
the energy model of the application (Power analysis tab) and a 1 ms time step.

  Idle state      the network without input spikes, with only the initial state active: synaptic events
                  per time step and power, over 500 time steps
  Input events    10 random sequences (seeds 1 to 10) of 320 input events at exactly the minimum spacing
                  of each implementation (3 time steps in the pipelined one, 1 in the parallel one); each
                  input spikes in an event with probability 0.5. To leave out the silent steps at the start
                  and the end of the run, the values are measured over the 300 events from the 11th one,
                  in which every time step belongs to the steady state: mean power at the maximum input
                  rate (idle power included), and synaptic events and energy per input event in addition
                  to those of the idle state. The table gives the mean of the 10 sequences
Every simulation is the one of the Simulate tab of the application, with manual input spikes. The
energy is computed from the spikes of every neuron, so it is the same in the ideal simulator and on
SpiNNaker when the spikes are the same. A run passes if the application finds no difference with the
reference automaton and, on SpiNNaker, every neuron gives exactly the same spikes as in the ideal
simulator. These values are theoretical estimates, not hardware measurements, and they exclude the spike
sources and the static power of the platform.

Usage:
  energy.py run OUT_DIR            ideal simulator and SpiNNaker (the energy is computed in both)
  energy.py run OUT_DIR --ideal    only the ideal simulator (no SpiNNaker or packages needed)
  energy.py summary [DIR]          table of results (by default, those in results/)
"run" saves energy.json. The archived results are never overwritten.
Exit code: 0 all the runs pass, 1 some run fails, 2 it cannot start."""
import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "fsm_snn_app")
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, APP)
from fsm_snn.backends import available_backends, spinnaker_reachable  # noqa: E402
from fsm_snn.builder import build, min_event_gap  # noqa: E402
from fsm_snn.energy import estimate  # noqa: E402
from fsm_snn.inputs import generate  # noqa: E402
from fsm_snn.pipeline import run as simulate_tab  # noqa: E402

ARCHS = ("pipelined", "parallel")
NETWORKS = (("simple", "simple_FSM"), ("complex", "pattern_detector"))
EVENTS, MARGIN, SEEDS = 320, 10, range(1, 11)
IDLE_STEPS, IDLE_FROM, IDLE_TO = 600, 50, 550


def design(name, arch):
    with open(os.path.join(APP, "designs", name + ".json"), encoding="utf-8") as f:
        return dict(json.load(f), architecture=arch)


def matches_reference(out):
    m = out["metrics"]
    rows = all(r["spikes"] == r["expected"] for r in out["rows"] if r.get("expected") is not None)
    return bool(m["state_agreement"] == 1 and m["final_state_ok"] is not False and m["fp"] == m["fn"] == 0 and rows)


def window(net, spikes, a, b):
    """Energy (pJ) and synaptic events of the time steps a <= t < b."""
    w = {k: [t for t in v if a <= t < b] for k, v in spikes.items()}
    e = estimate(net, w, b - a, 1.0)
    return e["run"]["energy_pj"], sum(x["spikes"] * x["fan_out"] for x in e["neurons"])


def simulate(spec, simulator, manual, total_time=None):
    out = simulate_tab(spec, dict(backend=simulator, mode="manual", manual=manual, dt=1.0, save=False,
                                  total_time=total_time))
    if not out["ok"]:
        raise RuntimeError("; ".join(out["errors"]))
    return out, {r["idx"]: r["spikes"] for r in out["all_rows"]}


def run_network(case, name, arch, simulators):
    spec = design(name, arch)
    net, gap = build(spec), min_event_gap(spec)
    rows = []
    for simulator in simulators:
        _, idle = simulate(spec, simulator, {i: "" for i in spec["inputs"]}, total_time=IDLE_STEPS)
        e_idle, y_idle = (x / (IDLE_TO - IDLE_FROM) for x in window(net, idle, IDLE_FROM, IDLE_TO))
        runs = []
        for seed in SEEDS:
            inp = generate(spec, mode="random", n_events=EVENTS, min_gap=gap, max_gap=gap, p_input=0.5, seed=seed)
            steps = [t for t, _ in inp["events"]]
            assert all(y - x == gap for x, y in zip(steps, steps[1:]))
            out, spikes = simulate(spec, simulator, {i: ", ".join(map(str, v)) for i, v in inp["trains"].items()})
            a, b = steps[MARGIN], steps[EVENTS - MARGIN]
            energy, synaptic = window(net, spikes, a, b)
            n = (b - a) // gap
            runs.append(dict(seed=seed, events=len(out["events"]), steps=out["duration"],
                             spikes=sum(map(len, spikes.values())), reference_ok=matches_reference(out),
                             power_uW=energy / (b - a) / 1e3, event_nJ=(energy - e_idle * (b - a)) / n / 1e3,
                             event_synaptic=(synaptic - y_idle * (b - a)) / n, spike_trains=spikes))
        rows.append(dict(network=case, arch=arch, simulator=simulator, neurons=len(net.neurons), spacing=gap,
                         idle_synaptic_per_step=y_idle, idle_uW=e_idle / 1e3, idle_spikes=idle, runs=runs))
    if len(rows) == 2:                                        # SpiNNaker against the ideal simulator
        i, s = rows
        s["idle_differing"] = sum(i["idle_spikes"][k] != s["idle_spikes"][k] for k in i["idle_spikes"])
        for ri, rs in zip(i["runs"], s["runs"]):
            rs["differing"] = sum(ri["spike_trains"][k] != rs["spike_trains"][k] for k in ri["spike_trains"])
    for r in rows:                                            # the spikes themselves are not saved
        del r["idle_spikes"]
        for x in r["runs"]:
            del x["spike_trains"]
    return rows


def passes(r):
    return not r.get("idle_differing") and all(x["reference_ok"] and not x.get("differing") for x in r["runs"])


def summary(folder):
    with open(os.path.join(folder, "energy.json"), encoding="utf-8") as f:
        rows = json.load(f)
    print(f"{'network':<20}{'simulator':<11}{'idle synaptic':>14}{'idle':>9}{'synaptic events':>17}{'energy per':>12}"
          f"{'mean power at':>15}\n{'':<31}{'events/step':>14}{'power':>9}{'per input event':>17}{'input event':>12}"
          f"{'maximum rate':>15}")
    for r in rows:
        m = {k: statistics.mean(x[k] for x in r["runs"]) for k in ("event_synaptic", "event_nJ", "power_uW")}
        idle = (f"{r['idle_synaptic_per_step']:>14.0f}{r['idle_uW']:>6.1f} uW" if "idle_uW" in r else f"{'not run':>23}")
        print(f"{r['network'] + ', ' + r['arch']:<20}{r['simulator']:<11}{idle}{m['event_synaptic']:>17.0f}{m['event_nJ']:>9.0f} nJ{m['power_uW']:>12.0f} uW"
              + ("" if passes(r) else "   FAIL"))
    bad = sum(not passes(r) for r in rows)
    print(f"RESULT: {f'{bad} of {len(rows)} networks FAIL' if bad else f'all {len(rows)} networks pass'} "
          f"({sum(len(r['runs']) for r in rows)} runs with input events)")
    return not bad


def run(folder, ideal_only):
    folder = os.path.abspath(folder)
    if os.path.exists(os.path.join(folder, "energy.json")):
        print("That folder already has results, which are never overwritten: choose another one.")
        return 2
    if not ideal_only:
        b = next(x for x in available_backends() if x["id"] == "spinnaker")
        ok, why = spinnaker_reachable() if b["available"] else (False, b["reason"])
        if not ok:
            print(f"SpiNNaker cannot be used: {why}\nUse --ideal to run the test only in the ideal simulator.")
            return 2
    simulators = ["ideal"] if ideal_only else ["ideal", "spinnaker"]
    rows = []
    for case, name in NETWORKS:
        for arch in ARCHS:
            rows += run_network(case, name, arch, simulators)
            print(f"{case} {arch}: done", flush=True)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "energy.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
        f.write("\n")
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
