"""Scaling study: resources and behavior of the networks built by the application for two families of
FSMs, with n = 2 to 10, in both implementations (pipelined and parallel).

Families:
  counter   n-state cyclic counter (template of the application): each input event with its input
            advances to the next state
  detector  detector of a sequence of n symbols over the inputs A and B (ABAB...), which detects
            overlapping patterns: the start state is always active, each state P_k advances with the
            next symbol of the sequence and returns to the start otherwise
For each of the 36 networks, the resources (neurons and synapses, spike sources excluded) and the
latency of the states are those given by the application. Each network receives 3 random sequences of
150 input events (seeds 0, 1 and 2; each input spikes in an event with probability 0.6) at exactly the
minimum spacing of its implementation (3 time steps in the pipelined one, 1 in the parallel one), with
a 1 ms time step. Every simulation is the one of the Simulate tab of the application, with manual input
spikes. A run passes if the application finds no difference with the reference automaton and, on
SpiNNaker, every neuron gives exactly the same spikes as in the ideal simulator.

Usage:
  scaling.py run OUT_DIR [MAX_RUNS]   ideal simulator and SpiNNaker (resumable with the same command)
  scaling.py run OUT_DIR --ideal      only the ideal simulator (no SpiNNaker or packages needed)
  scaling.py summary [DIR]            resources, growth per state or symbol, and saved results
                                      (by default, those in results/)
  scaling.py figure [DIR [OUT.png]]   figure of the neurons and synapses against n (matplotlib)
"run" saves one line per run in scaling.jsonl. The archived results are never overwritten.
Exit code: 0 all the runs pass, 1 some run fails, 2 it cannot start."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "fsm_snn_app")
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, APP)
from fsm_snn import spec as SP  # noqa: E402
from fsm_snn.backends import available_backends, spinnaker_reachable  # noqa: E402
from fsm_snn.builder import min_event_gap, summary as resources  # noqa: E402
from fsm_snn.inputs import generate  # noqa: E402
from fsm_snn.pipeline import run as simulate_tab  # noqa: E402
from fsm_snn.spec import OFF, ON, normalise  # noqa: E402

ARCHS = ("pipelined", "parallel")
FAMILIES = ("counter", "detector")
SIZES = range(2, 11)
SEEDS = range(3)


def detector(sequence):
    n, other = len(sequence), {"A": "B", "B": "A"}
    states = [dict(id=f"s{k}", name="Start" if k == 0 else "Detected" if k == n else f"P{k}",
                   initial=(k == 0), accepting=(k == n)) for k in range(n + 1)]
    transitions = [dict(id=f"t{k}", **{"from": f"s{k}", "to": f"s{k + 1}"}, options=[{c: ON, other[c]: OFF}])
                   for k, c in enumerate(sequence)]
    transitions += [dict(id=f"f{k}", **{"from": f"s{k}", "to": "s0"}, options=[{other[c]: ON}])
                    for k, c in enumerate(sequence) if k > 0]
    transitions += [dict(id="d", **{"from": f"s{n}", "to": "s0"}, options=[{"A": ON}, {"B": ON}])]
    return normalise(dict(name=f"detector {sequence}", inputs=["A", "B"], states=states, transitions=transitions))


def network(family, n, arch):
    spec = SP.template_counter(n) if family == "counter" else detector(("AB" * n)[:n])
    return normalise(dict(spec, architecture=arch))


def manual_ms(trains):
    return {i: ", ".join(map(str, v)) for i, v in trains.items()}


def matches_reference(out):
    m = out["metrics"]
    rows = all(r["spikes"] == r["expected"] for r in out["rows"] if r.get("expected") is not None)
    return bool(m["state_agreement"] == 1 and m["final_state_ok"] is not False and m["fp"] == m["fn"] == 0 and rows)


def run_case(family, n, arch, seed, simulators):
    spec = network(family, n, arch)
    gap = min_event_gap(spec)
    inp = generate(spec, mode="random", n_events=150, min_gap=gap, max_gap=gap, p_input=0.6, seed=seed)
    c = resources(spec)
    rows, ideal = [], None
    for simulator in simulators:
        out = simulate_tab(spec, dict(backend=simulator, mode="manual", manual=manual_ms(inp["trains"]), dt=1.0, save=False))
        if not out["ok"]:
            raise RuntimeError("; ".join(out["errors"]))
        spikes = {r["idx"]: r["spikes"] for r in out["all_rows"]}
        row = dict(family=family, n=n, arch=arch, seed=seed, simulator=simulator, neurons=c["neurons"],
                   synapses=c["synapses"], state_latency=c["state_latency"], spacing=gap, events=len(out["events"]),
                   steps=out["duration"], spikes=sum(map(len, spikes.values())), reference_ok=matches_reference(out))
        assert len(spikes) == c["neurons"]
        if simulator == "ideal":
            ideal = spikes
        else:
            row["differing"] = sum(ideal[k] != spikes[k] for k in ideal)
        rows.append(row)
    return rows


def passes(r):
    return r["reference_ok"] and not r.get("differing")


def load(folder):
    with open(os.path.join(folder, "scaling.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def table(rows):
    """Resources of each network: {(family, arch): [(n, neurons, synapses, latency), ...]}."""
    t = {}
    for r in rows:
        t.setdefault((r["family"], r["arch"]), {})[r["n"]] = (r["n"], r["neurons"], r["synapses"], r["state_latency"])
    return {k: [v[n] for n in sorted(v)] for k, v in t.items()}


def summary(folder):
    rows = load(folder)
    print("Resources (neurons / synapses) and latency of the states, in time steps:")
    for (family, arch), v in sorted(table(rows).items()):
        steps = [(b[1] - a[1], b[2] - a[2]) for a, b in zip(v, v[1:])]
        growth = ""
        if steps:
            mean = (sum(s[0] for s in steps) / len(steps), sum(s[1] for s in steps) / len(steps))
            growth = (f"; increase per state or symbol: {sorted(set(steps))}, "
                      f"mean {mean[0]:.2f} neurons and {mean[1]:.2f} synapses")
        print(f"  {family:<9}{arch:<10}" + "  ".join(f"{n}: {x}/{y}" for n, x, y, _ in v)
              + f"\n  {'':<19}latency {sorted({x[3] for x in v})}" + growth)
    print("Runs (3 sequences of 150 input events per network):")
    for simulator in ("ideal", "spinnaker"):
        s = [r for r in rows if r["simulator"] == simulator]
        if s:
            bad = [f"{r['family']} {r['n']} {r['arch']} seed {r['seed']}" for r in s if not passes(r)]
            print(f"  {simulator:<10}{len(s)} runs: " + (f"FAIL in {bad}" if bad else "all pass"))
    bad = sum(not passes(r) for r in rows)
    print(f"RESULT: {f'{bad} of {len(rows)} runs FAIL' if bad else f'all {len(rows)} runs pass'}")
    return not bad


def figure(folder, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = table(load(folder))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    color = {"counter": "#2a78d6", "detector": "#eb6834"}
    label = {"counter": "Cyclic counter", "detector": "Sequence detector"}
    style = {"pipelined": ("-", "o"), "parallel": ("--", "s")}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), constrained_layout=True)
    for ax, column, title in zip(axes, (1, 2), ("Neurons", "Synapses")):
        for family in FAMILIES:
            for arch in ARCHS:
                v = t[(family, arch)]
                ls, mk = style[arch]
                ax.plot([x[0] for x in v], [x[column] for x in v], ls, marker=mk, ms=2.8, lw=1.2,
                        color=color[family], label=f"{label[family]}, {arch}")
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xlabel("$n$")
        ax.set_xticks(range(2, 11, 2))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", lw=0.4, color="#dddddd")
        ax.spines[["top", "right"]].set_visible(False)
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=6.3,
               handlelength=2.6, columnspacing=1.2)
    fig.savefig(out, dpi=400)
    print("saved", out)


def run(folder, ideal_only, max_runs):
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
    path = os.path.join(folder, "scaling.jsonl")
    done = {(r["family"], r["n"], r["arch"], r["seed"]) for r in load(folder)} if os.path.exists(path) else set()
    os.makedirs(folder, exist_ok=True)
    k = 0
    for family in FAMILIES:
        for n in SIZES:
            for arch in ARCHS:
                for seed in SEEDS:
                    if (family, n, arch, seed) in done or k >= max_runs:
                        continue
                    rows = run_case(family, n, arch, seed, simulators)
                    with open(path, "a", encoding="utf-8") as f:
                        for r in rows:
                            f.write(json.dumps(r) + "\n")
                    print(f"{family} {n} {arch} seed {seed}: "
                          + ", ".join(f"{r['simulator']} {'pass' if passes(r) else 'FAIL'}" for r in rows), flush=True)
                    k += 1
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
    p = commands.add_parser("figure")
    p.add_argument("dir", nargs="?", default=RESULTS)
    p.add_argument("out", nargs="?", default=None)
    args = parser.parse_args()
    if args.command == "run":
        sys.exit(run(args.out_dir, args.ideal, args.max_runs))
    if args.command == "figure":
        figure(args.dir, args.out or os.path.join(args.dir, "scaling.png"))
        sys.exit(0)
    sys.exit(0 if summary(args.dir) else 1)
