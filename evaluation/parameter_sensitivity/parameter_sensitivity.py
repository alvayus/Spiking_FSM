"""Sensitivity to the neuron and synapse parameters, on SpiNNaker, of the networks that the application
generates for the pattern detector (the complex case of the paper), in both implementations.

Inputs: the test "sequences" of pattern_detection/, i.e., the 3375 possible sequences of three input
symbols, each exactly once, with the input events at the minimum spacing of each implementation.
Every simulation is the one of the Simulate tab of the application (1 ms time step). The Boolean
behavior is preserved when every neuron gives exactly the same spikes as in the ideal simulator.
Tests (the other parameters keep their values in Table 1 of the paper, and the weights are 1 nA):
  sweep     one parameter at a time, from 5 % to 200 % of its value in increments of 5 %, and from
            300 % to 1000 % in increments of 100 %:
              threshold  v_thresh - v_rest (0.09 mV)
              w_exc      weight of the excitatory synapses (1 nA)
              w_inh      weight of the inhibitory synapses (1 nA)
              tau_syn    tau_syn_E and tau_syn_I, with the same value (0.1 ms)
              tau_m      tau_m (0.1 ms), with the same capacitance
  pairs     two parameters at a time, with 5 values of each one. The combinations in which one of them
            is at 100 % are already in "sweep", so there are 16 new combinations in each pair:
              threshold and w_exc, w_exc and w_inh, threshold and tau_syn: 50, 75, 100, 150 and 200 %
              tau_syn and tau_m: 100, 200, 300, 400 and 500 %
  corners   all the parameters that can be scaled at once: c_m, tau_m, tau_syn_E, tau_syn_I,
            v_thresh - v_rest and the two weights, each one at 50 % or 200 % of its value, in every
            combination, i.e., the 2^7 = 128 corners of the region of "pairs"
  random    all the parameters of "corners" at once, each one drawn log-uniformly from 10 % to 1000 % of
            its value (seed 2026), classified with the conditions (see the README) and kept until each
            implementation has 25 combinations in each group: inside the region, outside it because of
            conditions 1 or 2, outside it because of conditions 3 or 4, and near a limit (some condition
            within 5 % of the threshold). With 25 combinations inside the region and no failure, the
            failure rate inside it is below 3/25 = 12 % with 95 % confidence (rule of three)
  refrac    tau_refrac (0 in Table 1) from 0.1 to 1 time step in increments of 0.1: sPyNNaker turns any
            tau_refrac > 0 into at least one whole time step, so a neuron cannot fire in two
            consecutive steps, which the parallel implementation needs
  mismatch  the weight of each synapse is multiplied by a different random factor, from a Gaussian
            distribution of mean 1 and standard deviation 1, 2, 3, 4, 5, 10, 15 or 20 % (negative
            factors are replaced by 0), with 10 seeds (0 to 9), for v_thresh - v_rest = 0.09 mV
            (Table 1) and 0.05 mV

Usage:
  parameter_sensitivity.py run OUT.jsonl [MAX_RUNS]   run all the tests (it needs SpiNNaker)
  parameter_sensitivity.py summary [FILE.jsonl]       show saved results (by default, those in results/)
  parameter_sensitivity.py model [FILE.jsonl]         compare the saved results without mismatch with the
                                                     conditions deduced from the equations of sPyNNaker,
                                                     and with those equations (see the README)
  parameter_sensitivity.py figure [FILE.jsonl [OUT.png]]
                                                     draw those results in the plane of conditions 1 and
                                                     2 (by default, results/region.png; needs matplotlib)
"run" saves one line per network and can be resumed with the same command. The files in results/ are
never overwritten. Errors are saved and never retried; the test stops after 5 in a row. To stop it
safely between two runs, create a file called STOP next to the results. The ideal simulator does not
use these parameters, so it only gives the expected spikes.
Exit code of "run": 0 finished, 2 it cannot start, 3 MAX_RUNS reached, 4 STOP file, 5 errors."""
import itertools
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(ROOT, "pattern_detection"))
import pattern_detection as pd  # noqa: E402 - it also adds the application to the path
from fsm_snn import pynn_runner  # noqa: E402
from fsm_snn.backends import available_backends, spinnaker_reachable  # noqa: E402
from fsm_snn.builder import INIT_STEP, build  # noqa: E402
from fsm_snn.pipeline import _sim_defaults, fit_duration, make_inputs  # noqa: E402
from fsm_snn.pipeline import run as simulate_tab  # noqa: E402
from fsm_snn.spec import normalise  # noqa: E402

TABLE1 = dict(pynn_runner.DEFAULT_NEURON_PARAMS)
THRESHOLD = round(TABLE1["v_thresh"] - TABLE1["v_rest"], 6)            # 0.09 mV
PERCENTAGES = list(range(5, 201, 5)) + list(range(300, 1001, 100))
PARAMETERS = {"threshold": THRESHOLD, "w_exc": 1.0, "w_inh": 1.0, "tau_syn": TABLE1["tau_syn_E"], "tau_m": TABLE1["tau_m"]}
PAIRS = [("threshold", "w_exc", (50, 75, 100, 150, 200)), ("w_exc", "w_inh", (50, 75, 100, 150, 200)),
         ("threshold", "tau_syn", (50, 75, 100, 150, 200)), ("tau_syn", "tau_m", (100, 200, 300, 400, 500))]
SCALED = ("cm", "tau_m", "tau_syn_E", "tau_syn_I", "threshold", "w_exc", "w_inh")
CORNERS = (50, 200)                                                    # %
REFRAC = list(range(10, 101, 10))                                      # % of the time step


def corners():
    """The 128 combinations of the test "corners": {parameter: percentage}."""
    return [dict(zip(SCALED, xs)) for xs in itertools.product(CORNERS, repeat=len(SCALED))]


SIGMAS = (1, 2, 3, 4, 5, 10, 15, 20)                                   # %
SEEDS = range(10)
CENTRED_THRESHOLD = 0.05                                               # mV


K = {"pipelined": 1, "parallel": 4}     # most spikes through inhibitory synapses in the step before a neuron
                                       # fires, in the ideal simulation (the command "model" measures them)
RANDOM_SEED = 2026
RANDOM_RANGE = (10, 1000)               # % of the operating point, log-uniform, for each parameter of SCALED
RANDOM_PER_GROUP = 25                   # combinations of each group in each implementation (200 runs)
NEAR = 0.05                             # "near a limit": some condition within 5 % of the threshold
GROUPS = ("inside", "outside 1-2", "outside 3-4", "near a limit")


def margins(p, w, k, dt=1.0):
    """How far each condition is from its limit, as a fraction of the threshold (> 0: it holds)."""
    import math
    th = p["v_thresh"] - p["v_rest"]

    def dV(weight, tau_syn):
        return (weight * p["tau_m"] / p["cm"] * tau_syn / dt * (1 - math.exp(-dt / tau_syn))
                * (1 - math.exp(-dt / p["tau_m"])))
    E, I = dV(w["exc"], p["tau_syn_E"]), dV(w["inh"], p["tau_syn_I"])
    aE, aI, m = (math.exp(-dt / p[x]) for x in ("tau_syn_E", "tau_syn_I", "tau_m"))
    return [(E - th) / th, (th - E + I) / th, (th - E * aE) / th, (E - k * I * (aI + m) - th) / th]


def group(p, w, k):
    """Group of a combination for the test "random", from the conditions."""
    m = margins(p, w, k)
    if min(abs(x) for x in m) < NEAR:
        return "near a limit"
    if m[0] < 0 or m[1] < 0:
        return "outside 1-2"
    return "outside 3-4" if m[2] < 0 or m[3] < 0 else "inside"


def random_combinations():
    """The combinations of the test "random": all the parameters of SCALED at once, each one drawn
    log-uniformly in RANDOM_RANGE, kept until each implementation has RANDOM_PER_GROUP of each group."""
    import math
    out = []
    for n, arch in enumerate(pd.ARCHS):
        rng, need = random.Random(RANDOM_SEED + n), {g: RANDOM_PER_GROUP for g in GROUPS}
        lo, hi = (math.log(x) for x in RANDOM_RANGE)
        while any(need.values()):
            c = dict(test="random", arch=arch, parameters=list(SCALED),
                     percentages=[round(math.exp(rng.uniform(lo, hi)), 2) for _ in SCALED])
            g = group(*sim_parameters(c), K[arch])
            if need[g]:
                need[g] -= 1
                out.append(dict(c, group=g))
    return out


def configurations():
    """Every configuration tested, once; the one of Table 1 is the first one. Those with "arch" are only
    run in that implementation."""
    out = [dict(test="table1")]
    out += [dict(test="sweep", parameter=p, percentage=x, value=round(v * x / 100, 6))
            for p, v in PARAMETERS.items() for x in PERCENTAGES if x != 100]
    out += [dict(test="mismatch", threshold=t, sigma=s, seed=k)
            for t in (THRESHOLD, CENTRED_THRESHOLD) for s in SIGMAS for k in SEEDS]
    out += [dict(test="pairs", parameters=[a, b], percentages=[x, y],
                 values=[round(PARAMETERS[a] * x / 100, 6), round(PARAMETERS[b] * y / 100, 6)])
            for a, b, tested in PAIRS for x in tested for y in tested if 100 not in (x, y)]
    out += [dict(test="corners", parameters=list(SCALED), percentages=[x[p] for p in SCALED]) for x in corners()]
    out += [dict(test="refrac", parameter="tau_refrac", percentage=x) for x in REFRAC]
    out += random_combinations()
    return out


def runs():
    """(configuration, implementation) of every run."""
    return [(c, a) for c in configurations() for a in pd.ARCHS if c.get("arch", a) == a]


def simulation_parameters(c):
    """Neuron parameters and weights of a configuration, as given to the application."""
    v = dict(PARAMETERS)
    v["threshold"] = c.get("threshold", THRESHOLD)
    if c["test"] == "sweep":
        v[c["parameter"]] = c["value"]
    elif c["test"] == "pairs":
        v.update(zip(c["parameters"], c["values"]))
    neuron = dict(v_thresh=round(TABLE1["v_rest"] + v["threshold"], 6), tau_syn_E=v["tau_syn"],
                  tau_syn_I=v["tau_syn"], tau_m=v["tau_m"])
    weights = dict(exc=v["w_exc"], inh=v["w_inh"])
    if c["test"] in ("corners", "random"):
        base = dict(cm=TABLE1["cm"], tau_m=TABLE1["tau_m"], tau_syn_E=TABLE1["tau_syn_E"],
                    tau_syn_I=TABLE1["tau_syn_I"], threshold=THRESHOLD, w_exc=1.0, w_inh=1.0)
        x = {q: round(base[q] * y / 100, 6) for q, y in zip(c["parameters"], c["percentages"])}
        neuron = dict(cm=x["cm"], tau_m=x["tau_m"], tau_syn_E=x["tau_syn_E"], tau_syn_I=x["tau_syn_I"],
                      v_thresh=round(TABLE1["v_rest"] + x["threshold"], 6))
        weights = dict(exc=x["w_exc"], inh=x["w_inh"])
    elif c["test"] == "refrac":
        neuron["tau_refrac"] = round(c["percentage"] / 100 * 1.0, 6)          # of the time step of 1 ms
    return neuron, weights


class WithMismatch:
    """PyNN module that multiplies the weight of each synapse by its random factor."""

    def __init__(self, module, sigma, seed):
        self._module, self._sigma, self._rng = module, sigma / 100, random.Random(seed)

    def __getattr__(self, name):
        return getattr(self._module, name)

    def FromListConnector(self, synapses):  # noqa: N802 - PyNN name
        return self._module.FromListConnector(
            [(pre, post, w * max(0.0, self._rng.gauss(1.0, self._sigma)), d) for pre, post, w, d in synapses])


def simulate(case, simulator, c=None):
    """Spikes of every neuron, {neuron: [steps]}, with the simulation of the application."""
    neuron, weights = simulation_parameters(c) if c else ({}, {})
    original = pynn_runner.import_backend
    if c and c["test"] == "mismatch":
        pynn_runner.import_backend = lambda key: WithMismatch(original(key), c["sigma"], c["seed"])
    try:
        out = simulate_tab(case["spec"], dict(backend=simulator, mode="manual", manual=case["manual"], dt=1.0,
                                              save=False, neuron_params=neuron, weights=weights))
    finally:
        pynn_runner.import_backend = original
    if not out["ok"]:
        raise RuntimeError("; ".join(out["errors"]))
    return {r["idx"]: r["spikes"] for r in out["all_rows"]}


def prepare(arch):
    """Inputs, expected spikes and target patterns of one implementation."""
    symbols = pd.prepare_tests(pd.SEED)[0]["sequences"][0]
    spec, events, manual = pd.prepare_inputs(symbols, arch)
    detected = next(s["id"] for s in spec["states"] if s["name"] == "Detected")
    to_detected = {t["id"] for t in spec["transitions"] if t["to"] == detected}
    case = dict(spec=spec, manual=manual, events=len(events),
                gates=[n for t, _, n in build(spec).terms if t in to_detected],
                targets={events[k][0] for k in range(2, len(symbols)) if not pd.broken(symbols[k - 2:k + 1])})
    case["ideal"] = simulate(case, "ideal")
    return case


def result(case, spikes):
    detections = {t - pd.GATE_LATENCY for n in case["gates"] for t in spikes[n]}
    return dict(differing=sum(case["ideal"][n] != spikes[n] for n in case["ideal"]),
                TP=len(case["targets"] & detections), FP=len(detections - case["targets"]),
                FN=len(case["targets"] - detections), spikes=sum(map(len, spikes.values())))


def key(r):
    return json.dumps([r.get(k) for k in ("test", "parameter", "percentage", "threshold", "sigma", "seed",
                                          "parameters", "percentages", "arch")])


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main(out, max_runs):
    out = os.path.abspath(out)
    if os.path.normcase(out).startswith(os.path.normcase(RESULTS + os.sep)) and os.path.exists(out):
        print("The archived results are not overwritten: choose another file.")
        return 2
    b = next(x for x in available_backends() if x["id"] == "spinnaker")
    ok, why = spinnaker_reachable() if b["available"] else (False, b["reason"])
    if not ok:
        print(f"SpiNNaker cannot be used: {why}")
        return 2
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = {key(r) for r in load(out)} if os.path.exists(out) else set()
    cases = {arch: prepare(arch) for arch in pd.ARCHS}
    todo = [(c, arch) for c, arch in runs() if key(dict(c, arch=arch)) not in done]
    errors = 0
    for k, (c, arch) in enumerate(todo):
        if os.path.exists(os.path.join(os.path.dirname(out), "STOP")):
            return 4
        if k >= max_runs:
            return 3
        row, t0 = dict(c, arch=arch), time.time()
        try:
            row.update(result(cases[arch], simulate(cases[arch], "spinnaker", c)))
            errors = 0
        except Exception as e:  # noqa: BLE001 - saved, not retried
            row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            errors += 1
        row["wall_s"] = round(time.time() - t0, 1)
        with open(out, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{k + 1}/{len(todo)}] {row}", flush=True)
        if errors >= 5:
            return 5
    summary(out)
    return 0


def ranges(values, tested):
    """Consecutive tested values in which the behavior is preserved, as text."""
    out, start, last = [], None, None
    for v in tested + [None]:
        if v in values and v is not None:
            start, last = (v if start is None else start), v
        elif start is not None:
            out.append(f"{start} % to {last} %")
            start = None
    return ", ".join(out) or "none"


def summary(path):
    """Print the values of each parameter, and the cases with mismatch, that preserve the behavior."""
    rows = load(path)
    assert len({key(r) for r in rows}) == len(rows), "repeated runs"
    total = len(runs())
    print(f"{len(rows)} of {total} runs, {sum('error' in r for r in rows)} with errors")
    good = {key(r) for r in rows if "error" not in r and r["differing"] == 0 and not r["FP"] and not r["FN"]}
    run_keys = {key(r) for r in rows}
    base = {a for a in pd.ARCHS if key(dict(test="table1", arch=a)) in good}
    print("Parameters of Table 1:", ", ".join(f"{a} {'preserved' if a in base else 'NOT PRESERVED'}" for a in pd.ARCHS))
    print("\nOne parameter at a time: values that preserve the Boolean behavior (% of the value in Table 1)")
    for p, v in PARAMETERS.items():
        for a in pd.ARCHS:
            tested = sorted({r["percentage"] for r in rows if r.get("parameter") == p and r["arch"] == a}
                            | ({100} if any(r["test"] == "table1" and r["arch"] == a for r in rows) else set()))
            ok = {r["percentage"] for r in rows if r.get("parameter") == p and r["arch"] == a and key(r) in good}
            print(f"  {p:<10}{a:<10} {ranges(ok | ({100} if a in base else set()), tested)}   (100 % = {v:g})")
    print("\nTwo parameters at a time: # preserved, . not preserved, ? not run (values in %)")
    for p, q, tested in PAIRS:
        print(f"  {p} (rows) and {q} (columns): {', '.join(map(str, tested))}")
        for x in tested:
            cells = {}
            for a in pd.ARCHS:
                cells[a] = ""
                for y in tested:
                    c = dict(test="pairs", parameters=[p, q], percentages=[x, y], arch=a)
                    if x == y == 100:
                        c = dict(test="table1", arch=a)
                    elif 100 in (x, y):
                        c = dict(test="sweep", parameter=q if x == 100 else p, percentage=y if x == 100 else x, arch=a)
                    cells[a] += "?" if key(c) not in run_keys else "#" if key(c) in good else "."
            print(f"    {x:<6}" + "   ".join(f"{a} {s}" for a, s in cells.items()))
    corner = [r for r in rows if r["test"] == "corners"]
    if corner:
        print("\nAll the parameters at once (corners: 50 % or 200 % each): preserved, of those run")
        for a in pd.ARCHS:
            x = [r for r in corner if r["arch"] == a]
            print(f"  {a:<10} {sum(key(r) in good for r in x)}/{len(x)}")
    rand = [r for r in rows if r["test"] == "random"]
    if rand:
        print("\nRandom combinations of all the parameters at once: preserved, of those run, in each group")
        for a in pd.ARCHS:
            print(f"  {a:<10} " + ", ".join(f"{g} {sum(key(r) in good for r in rand if r['arch'] == a and r['group'] == g)}"
                                           f"/{sum(r['arch'] == a and r['group'] == g for r in rand)}" for g in GROUPS))
    refrac = [r for r in rows if r["test"] == "refrac"]
    if refrac:
        print("\ntau_refrac (% of the time step): values that preserve the Boolean behavior")
        for a in pd.ARCHS:
            ok = {r["percentage"] for r in refrac if r["arch"] == a and key(r) in good}
            print(f"  {a:<10} {ranges(ok, sorted({r['percentage'] for r in refrac if r['arch'] == a}))}")
    print("\nWeight mismatch: networks that preserve the Boolean behavior, of those run")
    print("  " + "v_thresh - v_rest".ljust(19) + "network".ljust(11) + "".join(f"{s} %".rjust(8) for s in SIGMAS))
    for t in (THRESHOLD, CENTRED_THRESHOLD):
        for a in pd.ARCHS:
            cells = []
            for s in SIGMAS:
                x = [r for r in rows if r["test"] == "mismatch" and (r["threshold"], r["arch"], r["sigma"]) == (t, a, s)]
                cells.append(f"{sum(key(r) in good for r in x)}/{len(x)}".rjust(8))
            print(f"  {f'{t:g} mV':<19}{a:<11}" + "".join(cells))


def network(case):
    """Synapses, input spikes and expected spikes of a case, as arrays: WE[i, j] (WI[i, j]) is the number of
    excitatory (inhibitory) synapses from i to neuron j, where i is a neuron or, after them, a source;
    S[t, k] tells whether source k sends a spike at step t; ideal[t, j] whether neuron j fires at step t."""
    import numpy as np
    spec = normalise(case["spec"])
    p = _sim_defaults(dict(mode="manual", manual=case["manual"], dt=1.0))
    inp = make_inputs(spec, p)
    T = fit_duration(inp, p)[0]
    d = build(spec).to_dict()
    n, ns = len(d["neurons"]), len(d["sources"])
    WE, WI = np.zeros((n + ns, n)), np.zeros((n + ns, n))
    for pre, post, rec, delay in d["conns"]:
        assert delay == 1, "every synapse has a delay of one time step"
        (WE if rec == "exc" else WI)[int(pre[1]) + (n if pre[0] == "src" else 0), post] += 1
    S = np.zeros((T, ns), dtype=bool)
    for k, src in enumerate(d["sources"]):
        for t in (inp["trains"].get(src["input"], []) if src["kind"] == "input" else [INIT_STEP]):
            if t < T:
                S[t, k] = True
    ideal = np.zeros((T, n), dtype=bool)
    for j, ts in case["ideal"].items():
        ideal[ts, j] = True
    return WE, WI, S, ideal


def inputs_per_step(WE, WI, S, ideal):
    """Spikes received by each neuron in each step through excitatory and inhibitory synapses (delay 1)."""
    import numpy as np
    sent = np.concatenate([ideal, S], axis=1)                       # neurons, then sources
    sent = np.vstack([np.zeros((1, sent.shape[1]), dtype=bool), sent[:-1]])
    return sent @ WE, sent @ WI


def sim_parameters(c):
    """Neuron parameters (those of Table 1 with the changes of the configuration) and weights."""
    neuron, weights = simulation_parameters(c) if c["test"] != "table1" else ({}, {})
    p = dict(TABLE1, **neuron)
    return p, dict(dict(exc=1.0, inh=1.0), **weights)


def spynnaker_equations(net, p, w, dt=1.0):
    """Spikes of every neuron, ideal[t, j], with the update equations of IF_curr_exp in sPyNNaker 7.3.0
    (neuron_model_lif_impl.h, synapse_types_exponential_impl.h, threshold_type_static.h,
    neuron_impl_standard.h), in floating point instead of the fixed point of SpiNNaker. In each step:
    the spikes that arrive add w * tau_syn / dt * (1 - exp(-dt / tau_syn)) to their synaptic current;
    V = alpha - exp(-dt / tau_m) * (alpha - V), with alpha = v_rest + tau_m / cm * (I_E - I_I), unless the
    neuron is refractory; the neuron fires if V >= v_thresh, and then V = v_reset and it is refractory for
    ceil(tau_refrac / dt) steps; the synaptic currents are multiplied by exp(-dt / tau_syn)."""
    import math
    import numpy as np
    WE, WI, S, ideal = net
    T, n = ideal.shape
    aE, aI = math.exp(-dt / p["tau_syn_E"]), math.exp(-dt / p["tau_syn_I"])
    gE, gI = w["exc"] * p["tau_syn_E"] / dt * (1 - aE), w["inh"] * p["tau_syn_I"] / dt * (1 - aI)
    m, R = math.exp(-dt / p["tau_m"]), p["tau_m"] / p["cm"]
    refractory = math.ceil(p["tau_refrac"] / dt - 1e-9) if p["tau_refrac"] > 0 else 0
    V, IE, II = np.full(n, p["v_rest"]), np.zeros(n), np.zeros(n)
    timer, out = np.zeros(n, dtype=int), np.zeros((T, n), dtype=bool)
    sent = np.zeros(n + S.shape[1], dtype=bool)
    for t in range(T):
        IE += gE * (sent @ WE)
        II += gI * (sent @ WI)
        alpha = p["v_rest"] + R * (IE - II)
        free = timer <= 0
        V = np.where(free, alpha - m * (alpha - V), V)
        timer = np.where(free, timer, timer - 1)
        out[t] = V >= p["v_thresh"]
        V = np.where(out[t], p["v_reset"], V)
        timer = np.where(out[t], refractory, timer)
        sent = np.concatenate([out[t], S[t]])
        IE *= aE
        II *= aI
    return out


def conditions(p, w, k, dt=1.0):
    """The conditions deduced from the equations, {name: holds}. k: most spikes received through inhibitory
    synapses in the step before a neuron must fire."""
    import math

    def dV(weight, tau_syn):     # change of V in one step, from rest, due to one spike
        return (weight * p["tau_m"] / p["cm"] * tau_syn / dt * (1 - math.exp(-dt / tau_syn))
                * (1 - math.exp(-dt / p["tau_m"])))
    th = p["v_thresh"] - p["v_rest"]
    E, I = dV(w["exc"], p["tau_syn_E"]), dV(w["inh"], p["tau_syn_I"])
    aE, aI, m = (math.exp(-dt / p[x]) for x in ("tau_syn_E", "tau_syn_I", "tau_m"))
    return {"1 fires": E >= th, "2 inhibited": E - I < th, "3 no repeat": E * aE < th,
            "4 previous inhibition": E - k * I * (aI + m) >= th}


def model(path):
    """Compare the saved results without mismatch with the conditions and with the equations of sPyNNaker."""
    rows = [r for r in load(path) if "error" not in r and r["test"] != "mismatch"]
    nets, k = {}, {}
    print("Spikes received by a neuron in one step, in the ideal simulation (complex case):")
    for a in pd.ARCHS:
        nets[a] = network(prepare(a))
        exc, inh = inputs_per_step(*nets[a])
        fired = nets[a][3]
        assert exc.max() == 1 and (fired == ((exc == 1) & (inh == 0))).all()
        k[a] = int(inh[:-1][fired[1:]].max(initial=0))
        consecutive = int((fired[1:] & fired[:-1]).sum())
        print(f"  {a:<10} through excitatory synapses at most {int(exc.max())}, through inhibitory ones at most "
              f"{int(inh.max())}; in the step before a spike, through inhibitory synapses at most {k[a]}; "
              f"spikes in consecutive steps: {consecutive}")
    print("A neuron fires if and only if it receives a spike through an excitatory synapse and none through "
          "inhibitory synapses.")
    same, same_n, cond, wrong = 0, 0, 0, []
    for r in rows:
        p, w = sim_parameters(r)
        ideal = nets[r["arch"]][3]
        differing = int((spynnaker_equations(nets[r["arch"]], p, w) != ideal).any(axis=0).sum())
        c = conditions(p, w, k[r["arch"]])
        if p["tau_refrac"] > 0 and int((ideal[1:] & ideal[:-1]).sum()):
            c["refractory"] = False                    # a neuron cannot fire in two consecutive steps
        board = r["differing"] == 0
        same += (differing == 0) == board
        same_n += differing == r["differing"]
        cond += all(c.values()) == board
        if (differing == 0) != board or all(c.values()) != board:
            wrong.append((r, differing, [x for x, ok in c.items() if not ok]))
    print(f"\n{len(rows)} runs without mismatch (SpiNNaker):")
    print(f"  equations of sPyNNaker: same result in {same}, same number of differing neurons in {same_n}")
    print(f"  conditions:             same result in {cond}")
    print("Runs in which one of them does not give the result of SpiNNaker:")
    for r, differing, failed in wrong:
        what = {q: r[q] for q in ("parameter", "percentage", "parameters", "percentages") if q in r}
        print(f"  {r['test']:<7}{r['arch']:<10} {what}  differing neurons: SpiNNaker {r['differing']}, "
              f"equations {differing}; conditions not met: {', '.join(failed) or 'none'}")


def figure(path, out):
    """Saved results of the test "random" (or, without it, all those without mismatch) in the plane
    (dV_E / theta, dV_I / theta), where conditions 1 and 2 define the region theta <= dV_E < theta + dV_I,
    whatever the parameters that were changed."""
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    k, points = K, []
    rows = [r for r in load(path) if "error" not in r and r["test"] != "mismatch"]
    if any(r["test"] == "random" for r in rows):
        rows = [r for r in rows if r["test"] == "random"]
    for r in rows:
        p, w = sim_parameters(r)

        def dV(weight, tau_syn):
            return (weight * p["tau_m"] / p["cm"] * tau_syn * (1 - math.exp(-1 / tau_syn))
                    * (1 - math.exp(-1 / p["tau_m"])))
        th = p["v_thresh"] - p["v_rest"]
        c = conditions(p, w, k[r["arch"]])
        inside = c["1 fires"] and c["2 inhibited"]
        others = c["3 no repeat"] and c["4 previous inhibition"] and not (p["tau_refrac"] > 0 and
                                                                         r["arch"] == "parallel")
        points.append(dict(arch=r["arch"], x=dV(w["exc"], p["tau_syn_E"]) / th,
                           y=dV(w["inh"], p["tau_syn_I"]) / th, ok=r["differing"] == 0,
                           group="square" if inside and not others else "dot" if r["differing"] == 0 else "cross"))
    refrac_free = all(sim_parameters(r)[0]["tau_refrac"] == 0 for r in rows)
    blue, orange, ink, muted, shade = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e9e8e4"
    xs, ys = [q["x"] for q in points], [q["y"] for q in points]
    x0, x1, y0, y1 = min(xs) / 1.3, max(xs) * 1.3, min(ys) / 1.3, max(ys) * 1.3
    fig, axes = plt.subplots(2, 1, figsize=(8, 7.2), sharex=True)
    for ax, arch in zip(axes, ("pipelined", "parallel")):
        xx = np.logspace(0, math.log10(x1), 400)
        ax.fill_between(xx, np.maximum(xx - 1, y0), y1, color=shade, lw=0, zorder=0,
                        label="Conditions 1 and 2")
        ax.plot([1, 1], [y0, y1], color=muted, lw=0.8, zorder=1)
        ax.plot(xx, np.maximum(xx - 1, 1e-9), color=muted, lw=0.8, zorder=1)
        s = [q for q in points if q["arch"] == arch]
        g = [q for q in s if q["group"] == "dot"]
        ax.scatter([q["x"] for q in g], [q["y"] for q in g], s=11, c=blue, marker="o", lw=0.4,
                   edgecolors="white", zorder=3, label="Preserved on SpiNNaker")
        g = [q for q in s if q["group"] == "cross"]
        ax.scatter([q["x"] for q in g], [q["y"] for q in g], s=14, c=orange, marker="x", lw=0.8, zorder=3,
                   label="Not preserved")
        g = [q for q in s if q["group"] == "square"]
        ax.scatter([q["x"] for q in g], [q["y"] for q in g], s=14, facecolors="none",
                   edgecolors=[blue if q["ok"] else orange for q in g], marker="s", lw=0.8, zorder=2,
                   label="Not preserved, condition 3 or 4 not met" if refrac_free else
                   "Not preserved, condition 3, 4 or refractory period not met")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_title(arch.capitalize(), color=ink, fontsize=11)
        ax.set_ylabel(r"$\Delta V_I / \theta$", color=ink)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=muted)
    axes[-1].set_xlabel(r"$\Delta V_E / \theta$", color=ink)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               handletextpad=0.3, columnspacing=1.2, markerscale=1.5)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(out, dpi=200)
    for name in ("dot", "cross", "square"):
        print(f"{name:<7}", {a: sum(q["group"] == name and q["arch"] == a for q in points) for a in k})
    print("saved", out)


if __name__ == "__main__":
    args = sys.argv[2:]
    if sys.argv[1:2] == ["run"] and args:
        sys.exit(main(args[0], int(args[1]) if len(args) > 1 else 10 ** 9))
    elif sys.argv[1:2] == ["summary"]:
        summary(args[0] if args else os.path.join(RESULTS, "parameter_sensitivity.jsonl"))
    elif sys.argv[1:2] == ["model"]:
        model(args[0] if args else os.path.join(RESULTS, "parameter_sensitivity.jsonl"))
    elif sys.argv[1:2] == ["figure"]:
        figure(args[0] if args else os.path.join(RESULTS, "parameter_sensitivity.jsonl"),
               args[1] if len(args) > 1 else os.path.join(RESULTS, "region.png"))
    else:
        sys.exit(__doc__)
