"""Validation of the construction: N valid and different random FSMs, each in both implementations,
in the ideal simulator and on SpiNNaker.

Machines: 1-4 inputs, 1-6 states, 1 to 3 transitions per state on average (each with 1-3 options),
non-deterministic, with one or several initial states and self-loops (seed 2026). Machines that the
application rejects (no initial state) and repeated machines are not counted: machines are drawn
until there are N. Inputs: 120 random events at exactly the minimum spacing of the implementation.

Each network runs ALONE on SpiNNaker, as in the application (parameters of Table 1, 1 ms time step,
default time scale factor). Checks of every network:
  ideal_ref    ideal simulator = reference automaton (active states, final state, detections and
               every row of the Simulate tab)
  spinn_ref    SpiNNaker = reference automaton (same checks)
  differing    neurons whose spikes differ between SpiNNaker and the ideal simulator
  overexcited  (neuron, step) pairs with two or more excitatory spikes (ideal simulator)
Failures and errors are saved and never retried; the test stops after 5 consecutive errors. Both
implementations of a machine run before the next one. To stop safely between two runs, create a
file called STOP next to the results.

Usage:
  random_fsms.py run OUT.jsonl [N=500] [MAX_RUNS]   test in the ideal simulator and on SpiNNaker
  random_fsms.py run OUT.jsonl ... --ideal          test only in the ideal simulator: it needs neither
                                                    SpiNNaker nor any package (Python 3.9 or later)
  random_fsms.py summary [FILE.jsonl]               results per implementation
  random_fsms.py archive OUT.jsonl.gz [N=500]       save every FSM, network, inputs and ideal spikes
  random_fsms.py show K pipelined|parallel          print one archived case and its result
"run" can be resumed with the same command, and its results are not mixed with those of the other
mode. The files in results/ are never overwritten; by default, summary and show read them. Only
"run" without --ideal uses SpiNNaker; before starting, it checks PyNN and the board.
Exit code of "run": 0 all the networks pass, 1 some network fails, 2 it cannot start, 3 MAX_RUNS
reached (run it again to continue), 4 STOP file, 5 five errors in a row."""
import gzip
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(os.path.dirname(os.path.dirname(HERE)), "fsm_snn_app")
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(APP, "tests"))
sys.path.insert(0, APP)
from fsm_snn.analysis import analyse  # noqa: E402
from fsm_snn.backends import available_backends, simulate, spinnaker_reachable  # noqa: E402
from fsm_snn.builder import build, min_event_gap  # noqa: E402
from fsm_snn.inputs import generate  # noqa: E402
from fsm_snn.pynn_runner import run_pynn  # noqa: E402
from fsm_snn.spec import normalise, validate  # noqa: E402
from test_core import overexcited  # noqa: E402

SEED, EVENTS = 2026, 120
ARCHS = ("pipelined", "parallel")


def random_machine(rng):
    ni, ns = rng.randint(1, 4), rng.randint(1, 6)
    inputs = "ABCD"[:ni]
    states = [dict(id=f"s{k}", name=f"S{k}", initial=rng.random() < (0.6 if k == 0 else 0.2),
                   accepting=rng.random() < 0.3) for k in range(ns)]
    trans = []
    for k in range(rng.randint(1, 3 * ns)):
        opts = []
        for _ in range(rng.randint(1, 3)):
            o = {i: rng.choice(["on", "off"]) for i in inputs if rng.random() < 0.5}
            opts.append(o)
        trans.append(dict(id=f"t{k}", **{"from": f"s{rng.randrange(ns)}"}, to=f"s{rng.randrange(ns)}", options=opts))
    return dict(name="fuzz", inputs=list(inputs), states=states, transitions=trans)


def draw(n):
    """The first ``n`` valid and different machines, as (machine, [p_parallel, p_pipelined]), and how
    many were drawn. p is the probability of each input in each event."""
    rng = random.Random(SEED)
    out, drawn, seen = [], 0, set()
    while len(out) < n:
        m = random_machine(rng)
        p = [rng.choice([.3, .6, .9]) for _ in range(2)]
        drawn += 1
        key = json.dumps({a: m[a] for a in ("inputs", "states", "transitions")}, sort_keys=True)
        if key in seen or validate(normalise(dict(m, architecture="parallel")))[0]:
            continue
        seen.add(key)
        out.append((m, p))
    return out, drawn


def prepare(machines, k, arch):
    """(specification, network, inputs, number of time steps) of machine ``k``."""
    m, p = machines[k]
    s = normalise(dict(m, architecture=arch))
    net = build(s)
    g = min_event_gap(s)
    inp = generate(s, mode="random", n_events=EVENTS, min_gap=g, max_gap=g,
                   p_input=p[arch == "pipelined"], seed=k)
    steps = [e for e, _ in inp["events"]]
    assert all(b - a == g for a, b in zip(steps, steps[1:])), (k, arch, "spacing")
    return s, net, inp, steps[-1] + 30


def against_reference(s, net, inp, T, spikes):
    r = analyse(s, net, spikes, inp["events"], inp["trains"], T, dt=1.0)
    mm = r["metrics"]
    rows = sum(len(set(x["expected"]) ^ set(x["spikes"])) for x in r["rows"] if x.get("expected") is not None)
    return bool(mm["state_agreement"] == 1 and mm["final_state_ok"] is not False
                and mm["fn"] == mm["fp"] == 0 and rows == 0)


def failed(q):
    if "error" in q or not q["ideal_ref"] or q["overexcited"]:
        return True
    return not q.get("ideal_only") and (q.get("spinn_ref") is not True or q.get("differing") != 0)


def summary(path):
    """Print the results of each implementation; returns True if all the networks pass."""
    r = [json.loads(line) for line in open(path, encoding="utf-8")]
    ideal_only = any(q.get("ideal_only") for q in r)
    print("Simulators: ideal only (SpiNNaker not run)" if ideal_only else "Simulators: ideal and SpiNNaker")
    assert len({(q["k"], q["arch"]) for q in r}) == len(r), "repeated runs"
    for arch in ARCHS:
        x = [q for q in r if q["arch"] == arch]
        if x:
            print(f"{arch}: {len(x)} networks, {sum(map(failed, x))} with any failure {[q['k'] for q in x if failed(q)][:20]}; "
                  f"errors {sum('error' in q for q in x)}, ideal != reference {sum(not q['ideal_ref'] for q in x)}, "
                  + ("" if ideal_only else f"SpiNNaker != reference {sum(q.get('spinn_ref') is False for q in x)}, "
                     f"SpiNNaker != ideal {sum(bool(q.get('differing')) for q in x)}, ") +
                  f"overexcited {sum(bool(q['overexcited']) for q in x)}; "
                  f"neurons {min(q['neurons'] for q in x)}-{max(q['neurons'] for q in x)}, "
                  f"synapses {min(q['synapses'] for q in x)}-{max(q['synapses'] for q in x)}, "
                  f"spikes {sum(q.get('spikes_ideal' if ideal_only else 'spikes_spinn', 0) for q in x)}")
    both = {k for k in {q["k"] for q in r} if sum(q["k"] == k and not failed(q) for q in r) == 2}
    print(f"FSMs correct in both implementations: {len(both)}; networks: {len(r)}")
    bad = sum(map(failed, r))
    print(f"RESULT: {f'{bad} of {len(r)} networks FAIL' if bad or not r else f'all {len(r)} networks pass'}")
    return bool(r) and not bad


def new_file(path):
    """Absolute path of a new file, refusing to overwrite the archived results."""
    path = os.path.abspath(path)
    if os.path.normcase(path).startswith(os.path.normcase(RESULTS + os.sep)) and os.path.exists(path):
        sys.exit("The archived results are not overwritten: choose another file.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def archive(path, n):
    """One JSON line per network: the FSM, the generated network (neurons, sources and synapses), the
    input events and spike trains, and the spikes of every neuron in the ideal simulator."""
    path = new_file(path)
    machines, _ = draw(n)
    with gzip.GzipFile(path, "wb", mtime=0) as z:
        for k in range(n):
            for arch in ARCHS:
                s, net, inp, T = prepare(machines, k, arch)
                ideal = simulate(net, inp["trains"], "ideal", duration_steps=T)
                d = net.to_dict()
                row = dict(k=k, arch=arch, steps=T, seed=k, p_input=machines[k][1][arch == "pipelined"],
                           fsm=machines[k][0], network=d,
                           events=[[t, sorted(e)] for t, e in inp["events"]], trains=inp["trains"],
                           spikes_ideal=[list(ideal.get(i, [])) for i in range(len(d["neurons"]))])
                z.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
    print(f"{2 * n} networks saved in {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def show(k, arch):
    with gzip.open(os.path.join(RESULTS, "random_fsms_networks.jsonl.gz"), "rt", encoding="utf-8") as f:
        row = next(r for r in map(json.loads, f) if (r["k"], r["arch"]) == (k, arch))
    res = next(r for r in (json.loads(x) for x in open(os.path.join(RESULTS, "random_fsms.jsonl"), encoding="utf-8"))
               if (r["k"], r["arch"]) == (k, arch))
    m = row["fsm"]
    print(f"FSM {k}, {arch}: inputs {m['inputs']}, probability of each input {row['p_input']}, seed {row['seed']}")
    for x in m["states"]:
        print("  state", x["name"], "initial" if x["initial"] else "", "accepting" if x["accepting"] else "")
    for t in m["transitions"]:
        print("  transition", t["from"], "->", t["to"], "when any of", t["options"])
    print("first events (step, inputs):", row["events"][:8])
    print("neurons and their spikes in the ideal simulator (first 10 steps):")
    for i, (x, sp) in enumerate(zip(row["network"]["neurons"], row["spikes_ideal"])):
        print(f"  {i:3d} {x.get('label', '')}: {len(sp)} spikes {sp[:10]}")
    print("result:", res)


def main(out, n, max_runs, ideal_only):
    if not out.endswith(".jsonl"):
        print("The name of the results file must end in .jsonl")
        return 2
    out = new_file(out)
    if os.path.exists(out) and any(bool(json.loads(x).get("ideal_only")) != ideal_only for x in open(out, encoding="utf-8")):
        print("These results were obtained in the other mode (with or without --ideal): choose another file.")
        return 2
    if not ideal_only:
        b = next(x for x in available_backends() if x["id"] == "spinnaker")
        ok, why = (b["available"], b["reason"]) if not b["available"] else spinnaker_reachable()
        if not ok:
            print(f"SpiNNaker cannot be used: {why}")
            print("Use --ideal to run the test only in the ideal simulator.")
            return 2
    machines, drawn = draw(n)
    print("valid and different machines", len(machines), "drawn", drawn, flush=True)
    with open(out.replace(".jsonl", "_machines.json"), "w", encoding="utf-8") as f:
        json.dump([dict(id=k, machine=m, p_parallel=p[0], p_pipelined=p[1]) for k, (m, p) in enumerate(machines)], f)
    done, errors, runs = set(), 0, 0
    if os.path.exists(out):
        done = {(r["k"], r["arch"]) for r in map(json.loads, open(out, encoding="utf-8"))}
    for k in range(n):
        for arch in ARCHS:
            if (k, arch) in done:
                continue
            if os.path.exists(os.path.join(os.path.dirname(out), "STOP")):
                return 4
            if runs >= max_runs:
                return 3
            runs += 1
            s, net, inp, T = prepare(machines, k, arch)
            d = net.to_dict()
            row = dict(k=k, arch=arch, neurons=len(d["neurons"]), synapses=len(d["conns"]), steps=T)
            ideal = simulate(net, inp["trains"], "ideal", duration_steps=T)
            row["ideal_ref"] = against_reference(s, net, inp, T, ideal)
            row["overexcited"] = len(overexcited(net, inp["trains"], ideal))
            if ideal_only:
                row.update(ideal_only=True, spikes_ideal=sum(map(len, ideal.values())))
            else:
                t0 = time.time()
                try:
                    sp = run_pynn(d, inp["trains"], "spinnaker", dt=1.0, duration_steps=T)
                    row["spinn_ref"] = against_reference(s, net, inp, T, sp)
                    row["differing"] = sum(list(ideal.get(i, [])) != list(sp.get(i, []))
                                           for i in range(len(d["neurons"])))
                    row["spikes_ideal"] = sum(map(len, ideal.values()))
                    row["spikes_spinn"] = sum(map(len, sp.values()))
                    errors = 0
                except Exception as e:  # noqa: BLE001 - saved, not retried
                    row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                    errors += 1
                row["wall_s"] = round(time.time() - t0, 1)
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(("FAIL " if failed(row) else "ok   ") + str(row), flush=True)
            if errors >= 5:
                return 5
    return 0 if summary(out) else 1


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), [a for a in sys.argv[2:] if a != "--ideal"]
    if cmd == "run" and args:
        sys.exit(main(args[0], int(args[1]) if len(args) > 1 else 500,
                      int(args[2]) if len(args) > 2 else 10 ** 9, "--ideal" in sys.argv))
    elif cmd == "summary":
        sys.exit(0 if summary(args[0] if args else os.path.join(RESULTS, "random_fsms.jsonl")) else 1)
    elif cmd == "archive" and args:
        archive(args[0], int(args[1]) if len(args) > 1 else 500)
    elif cmd == "show" and len(args) == 2:
        show(int(args[0]), args[1])
    else:
        sys.exit(__doc__)
