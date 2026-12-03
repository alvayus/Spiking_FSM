"""Readable PyNN code of the network that implements a machine.

The code builds the network exactly as the application does (``pynn_runner``): one
population of spike sources, one population with every neuron (in the order of the
netlist) and one projection per kind of synapse, and it runs in the same pieces.
Each neuron gets a name after its role (its index in the population) and each
synapse a line with a comment that says what it does. It is generated from the same
netlist (``builder.build``), so it is the exact network that the application simulates.

* Network tab (``generate_code``): the network, the input spikes and the run.
* Simulate tab (``generate_code(..., simulation=True)``): the same code plus the
  comparison with the reference automaton and the saved results, so the script
  needs nothing but PyNN (and, optionally, matplotlib for the plot).
"""

from __future__ import annotations

import datetime as _dt
import re

from .analysis import _expected_state_steps
from .builder import INIT_STEP, build
from .reference import run_reference
from .pynn_runner import DEFAULT_WEIGHTS, RUN_CHUNK_STEPS, neuron_params_for, time_scale_factor
from .spec import normalise, option_to_text, validate


def _ident(text: str) -> str:
    t = re.sub(r"[^0-9A-Za-z_]+", "_", text).strip("_") or "x"
    return ("n_" + t) if t[0].isdigit() else t


def generate_code(spec: dict, params: dict | None = None, simulation: bool = False) -> dict:
    from .pipeline import _sim_defaults, fit_duration, make_inputs     # local import: avoids a cycle
    s = normalise(spec)
    errors, _ = validate(s)
    if errors:
        return dict(ok=False, errors=errors)
    p = _sim_defaults(params)
    net = build(s)
    inp = make_inputs(s, p)
    duration, _ = fit_duration(inp, p)
    st_by_id = {st["id"]: st for st in s["states"]}
    trans = {t["id"]: t for t in s["transitions"]}

    # ---- names: one per role (an index in the population, or three for a latch) ------
    used = {"sim", "cell", "connect", "inputs", "fsm", "SOURCE_SPIKES", "SYNAPSES", "STATE_NEURONS", "spikes",
            "active_steps", "output_steps", "done", "idx", "train", "DT", "DURATION", "W_EXC", "W_INH",
            "NEURON_PARAMS"}

    def unique(name):
        base, k = _ident(name), 2
        name = base
        while name in used:
            name = f"{base}_{k}"
            k += 1
        used.add(name)
        return name

    src_var = {}
    for i, src in enumerate(net.sources):
        src_var[i] = unique("in_" + src["label"]) if src["kind"] == "input" else unique("init")
    where = {}            # neuron index -> (population variable, index inside it)
    pops = []             # (variable, neuron index, comment)
    latch_of = {}
    for sid, (n1, n2, n3) in net.latches.items():
        var = unique("latch_" + st_by_id[sid]["name"])
        for j, n in enumerate((n1, n2, n3)):
            where[n] = (var, j)
        latch_of[sid] = var
    bypass = net.architecture == "parallel"
    sname = lambda sid: st_by_id[sid]["name"] if sid in st_by_id else sid
    term_info = {n: (tid, k) for tid, k, n in net.terms}
    n_options = {}        # AND gate conditions of each transition, as the builder made them
    for tid, k, _ in net.terms:
        n_options[tid] = max(n_options.get(tid, 0), k + 1)
    for i, n in enumerate(net.neurons):
        if i in where:
            continue
        kind, label = n["kind"], n["label"]
        if kind == "op":
            var, com = unique("OP"), "OP: Alt. OR (alternative OR gate) of the inputs (operation signal)"
        elif kind == "delay_line":
            var = unique("delay_" + label.replace(" +", "_plus"))
            com = f"delay line: {label.rsplit(' +', 1)[0]} repeated {n['k']} step{'s' if n['k'] > 1 else ''} later"
        elif kind == "delay":
            var, com = unique("delay"), "delay neuron of the AND gates (OP + 1)"
        elif kind == "term_relay":
            var = unique("plus1_" + label.replace(" +1", "").replace("→", "_"))
            com = f"AND gates of {label[:-3]} one step later (at most one of them fires)"
        elif kind == "not_input":
            name = label[4:]
            var, com = unique("NOT_" + name), f"NOT gate of input {name}"
        elif kind == "not_state":
            name = label[4:]
            var, com = unique("NOT_" + name), f"NOT gate of state {name} (S̄)"
        elif kind == "relay":
            var = unique("OR_in_" + n["input"])
            com = f"input neuron {n['input']} of the Alt. OR (alternative OR gate), inhibited by the inputs before it (at most one excites OP)"
        elif kind == "reset_relay":
            var = unique("reset_plus1_" + label.split(" ")[1])
            com = f"delay neuron: the AND gates that leave {label.split(' ')[1]} one step later"
        elif kind == "no_event":
            var, com = unique("guard_not_OP_now"), "bypass guard NOT OP(t) AND OP(t-1): input spikes 1 step before and none now (cancels bypass t-1)"
        elif kind == "nor":
            if n.get("role") == "set":
                var, com = unique("NOR_set_" + sname(n["sid"])), f"NOR gate of the Inh.-based OR of the AND gates that enter {sname(n['sid'])} (into its Set neuron N1)"
            else:
                var, com = unique("NOR_output"), "NOR gate of the Inh.-based OR of the AND gates that enter accepting states (into Output)"
        elif kind == "term":
            tid, k = term_info[i]
            t = trans[tid]
            a, b = st_by_id[t["from"]]["name"], st_by_id[t["to"]]["name"]
            via = n.get("via")
            var = unique(f"AND_{a}_{b}" + (f"_{k + 1}" if n_options[tid] > 1 else "")
                         + (f"_{ {'latch': 'latch', 'bypass 1': 'b1'}[via]}" if via else "") + (f"_{n['grp'] + 1}" if n.get("grp") else ""))
            com = f"AND gate of {a} -> {b}: {option_to_text(n['cond'] if 'cond' in n else t['options'][k])}" + (f" ({via})" if via else "")
        else:
            var, com = unique("output"), "output neuron"
        where[i] = (var, 0)
        pops.append((var, i, com))

    def index_name(n):
        var, j = where[n]
        return f"{var}[{j}]" if n in latch_neurons else var

    latch_neurons = {n for ns in net.latches.values() for n in ns}

    def ref(pre):
        return ("inputs", src_var[pre[1]]) if pre[0] == "src" else ("fsm", index_name(pre[1]))

    def name_of(pre):
        if pre[0] == "src":
            return net.sources[pre[1]]["label"]
        return net.neurons[pre[1]]["label"]

    # ---- one comment per synapse, grouped by the element it reaches -----------------
    def explain(pre, post, rec):
        pk = "src" if pre[0] == "src" else net.neurons[pre[1]]["kind"]
        src_kind = net.sources[pre[1]]["kind"] if pre[0] == "src" else None
        qk = net.neurons[post]["kind"]
        pn, qn = name_of(pre), net.neurons[post]["label"]
        if qk == "op":
            return "OP", f"{pn} drives OP"
        if qk == "relay":
            return "OP", (f"input {pn} drives its relay" if rec == "exc"
                          else f"input {pn} inhibits it (only one relay fires)")
        if qk == "no_event":
            return "NOT gates and delay neuron", ("OP excites it" if rec == "exc" else "OP inhibits it")
        if qk == "nor":
            return "Inh.-based OR gates", (f"{pn} excites {qn}" if rec == "exc" else f"{pn} fired: inhibits {qn}")
        if qk == "reset_relay" and rec == "inh":
            return "Delay lines", f"{pn} entered the state at the same time: it was not left"
        if qk in ("delay_line", "term_relay", "reset_relay"):
            return "Delay lines", f"{pn} -> {qn} (one step later)"
        if qk == "delay":
            return "NOT gates and delay neuron", "OP -> delay"
        if qk in ("not_input", "not_state"):
            if rec == "exc":
                return "NOT gates and delay neuron", f"OP excites {qn}"
            if qk == "not_input":
                return "NOT gates and delay neuron", f"input {pn} inhibits {qn}"
            if pk == "term_relay":
                return "NOT gates and delay neuron", f"{pn}: entered 3 steps before, not in the latch yet"
            if pk == "term":
                return "NOT gates and delay neuron", f"{pn}: entered 2 steps before, not in the latch yet"
            return "NOT gates and delay neuron", f"latch {pn.split('.')[0]} inhibits {qn} (state active)"
        if qk == "term":
            if pk == "delay":
                return "AND gates (transition terms)", f"delay excites {qn}"
            if pk == "not_state":
                return "AND gates (transition terms)", f"{pn}: source state {pn[4:]} must be active"
            if pk == "not_input":
                return "AND gates (transition terms)", f"{pn}: {pn[4:].split(' #')[0]} must spike"
            if pk == "no_event":
                return "AND gates (transition terms)", f"{pn}: cancels bypass 1 when there are no input spikes now"
            if pk == "term":
                return "AND gates (transition terms)", (f"bypass 1: {pn} enters the source state" if rec == "exc"
                                                        else f"{pn} changed the source state 1 step earlier")
            if pk == "latch":
                return "AND gates (transition terms)", f"{pn}: the source state was already active (the latch case fires)"
            if pk in ("term_relay", "reset_relay"):
                return "AND gates (transition terms)", f"{pn}: the source state was left 2 steps earlier"
            if pk == "latch":
                return "AND gates (transition terms)", f"latch {pn.split('.')[0]}: already active (bypass t-1 only for a state just entered)"
            if pk == "src" and rec == "exc":
                return "AND gates (transition terms)", f"input {pn} excites {qn} (its first positive input)"
            return "AND gates (transition terms)", f"input {pn}: {pn} must not spike"
        if qk == "latch":
            st = qn.split(".")[0]
            if src_kind == "init":
                return "Latches", f"{st} is active at start"
            if pk == "term":
                return "Latches", (f"{pn} resets {st}" if qn.endswith(("N2", "N3")) else
                                   f"{pn} sets {st} (OR gate)" if rec == "exc" else f"{pn} cancels a set of {st} still pending")
            if pk == "nor":
                return "Latches", f"{pn}: {st} was not entered (Inh.-based OR)"
            if pk in ("op", "delay", "delay_line"):
                return "Latches", f"{pn} excites the set neuron of {st} (Inh.-based OR)"
            if pk == "latch":
                return "Latches", "internal connections of the latch"
            return "Latches", ""
        if pk == "nor":
            return "Output", f"{pn}: no accepting state was entered"
        return "Output", f"{pn} excites Output (OR gate)"

    sections = {}
    for pre, post, rec, delay in net.conns:
        sec, com = explain(pre, post, rec)
        sections.setdefault(sec, []).append((pre, post, rec, delay, com))

    lines = []
    w = lines.append
    slug = _ident(s["name"]).lower()
    c = net.counts()
    if simulation:
        w("#!/usr/bin/env python3")
        w(f'"""Simulation of the spiking FSM "{s["name"]}" with PyNN, stand-alone.')
    else:
        w(f'"""PyNN implementation of the spiking FSM "{s["name"]}".')
    w("")
    w(f"Generated by the Spiking FSM builder on {_dt.datetime.now():%Y-%m-%d %H:%M}.")
    w(f"{c['neurons']} neurons and {c['synapses']} synapses ({c['excitatory']} excitatory, "
      f"{c['inhibitory']} inhibitory).")
    w("")
    w("The network is built as in the application: one population of spike sources, one")
    w("population with every neuron and one projection per kind of synapse. Each name below")
    w("is the index of a neuron in that population. Every state is a latch of three neurons:")
    w("the set neuron (N1) and the ring neurons (N2, N3), which keep spiking while the state")
    w("is active. Every synapse has weight 1 and a delay of one time step (longer delays go")
    w("through delay lines of relay neurons). No neuron ever receives two excitatory spikes")
    w("in the same step: OP is an OR of input relays that inhibit each other, and the other")
    w("OR gates are inhibition-based (a NOR neuron and an output neuron). Input spike times")
    w("come from the settings of the Simulate tab.")
    if bypass:
        w("")
        w("Parallel implementation: bypasses pass the transitions fired by the previous")
        w("input spikes on to the next ones, so input spikes may come closer together.")
        w("Each term has a latch AND gate and bypass 1 AND gates (one per group of AND gates")
        w("that can enter its source state together, with priority), and at most one fires.")
    if simulation:
        w("")
        w("The script builds the network, runs it, compares the states (and Output) with")
        w("the reference automaton computed by the application, and saves the spikes and")
        w(f"a raster plot in ./results_{slug}/. It only needs PyNN with sPyNNaker")
        w("(matplotlib is optional, for the plot). Run it on the computer connected to the")
        w(f"SpiNNaker board:  python run_{slug}.py")
    w('"""')
    w("")
    w("import pyNN.spiNNaker as sim")
    w("")
    w(f"DT = {float(p['dt'])}                         # time step (ms)")
    wts = dict(DEFAULT_WEIGHTS)
    wts.update(p.get("weights") or {})
    w(f"W_EXC, W_INH = {wts['exc']}, {wts['inh']}       # synaptic weights (nA)")
    nparams = neuron_params_for(float(p["dt"]), p.get("neuron_params"))
    if float(p["dt"]) != 1.0:
        w("# Table 1 (for 1 ms) with its time constants and capacitance scaled by DT, so that")
        w("# the neurons behave the same, counted in time steps")
    w("NEURON_PARAMS = {")
    for k, v in nparams.items():
        w(f"    {k!r}: {v},")
    w("}")
    w(f"DURATION = {duration}                     # simulated time steps")
    w("")
    tsf = max(time_scale_factor(float(p["dt"])), int(p.get("time_scale_factor") or 1))
    w("sim.setup(timestep=DT, min_delay=DT" + (f", time_scale_factor={tsf})   # {tsf} times slower than real time"
                                              if tsf > 1 else ")"))
    w("cell = sim.IF_curr_exp(**NEURON_PARAMS)")
    w("")
    w("# ------------------------------------------------------------ spike sources")
    w("# one population of spike sources (one per input, plus the initialisation source),")
    w("# as in the application; each name is the index of a source in it")
    w("SOURCE_SPIKES = [                  # time steps in which each source spikes")
    for i, src in enumerate(net.sources):
        if src["kind"] == "input":
            times = sorted(float(x) for x in inp["trains"].get(src["input"], []))
            w(f"    {times!r},   # {src_var[i]}: input {src['label']}")
        else:
            w(f"    [{float(INIT_STEP)}],   # {src_var[i]}: sets the states active at start")
    w("]")
    w(", ".join(src_var[i] for i in range(len(net.sources))) + " = "
      + ", ".join(str(i) for i in range(len(net.sources))))
    w("inputs = sim.Population(len(SOURCE_SPIKES), sim.SpikeSourceArray(")
    w('    spike_times=[[t * DT for t in steps] for steps in SOURCE_SPIKES]), label="inputs")')
    w("")
    w("# ------------------------------------------------------------ neurons")
    w("# one population with every neuron, as in the application; each name is the index")
    w("# of a neuron in it (three indices for a latch: [N1 set, N2 ring, N3 ring])")
    decl = {}
    for var, n, com in pops:
        decl[n] = f"{var} = {n}   # {com}"
    for sid, var in latch_of.items():
        st = st_by_id[sid]
        ns = net.latches[sid]
        extra = ", active at start" if st["initial"] else ""
        decl[min(ns)] = f"{var} = {list(ns)!r}   # latch of state {st['name']}{extra}"
    for n in sorted(decl):
        w(decl[n])
    w(f'fsm = sim.Population({len(net.neurons)}, cell, label="fsm")')
    w('fsm.record("spikes")                # every neuron, as in the application')
    w("")
    w("# ------------------------------------------------------------ synapses")
    w("# (index in the source population, index in fsm, delay in time steps), grouped as in")
    w("# the application: one projection per source population and receptor")
    groups = []
    for pre, post, rec, delay in net.conns:
        key = ("inputs" if pre[0] == "src" else "fsm", "excitatory" if rec == "exc" else "inhibitory")
        if key not in groups:
            groups.append(key)
    w("SYNAPSES = {" + ", ".join(f"{k!r}: []" for k in groups) + "}")
    w("")
    w("")
    w("def connect(pre, receptor, conns):")
    w('    """pre: "inputs" or "fsm"; conns: list of (index in pre, index in fsm, delay in steps)."""')
    w("    SYNAPSES[pre, receptor] += conns")
    w("")
    w("")
    order = ["OP", "Delay lines", "NOT gates and delay neuron", "AND gates (transition terms)", "Inh.-based OR gates",
             "Latches", "Output"]
    for sec in order:
        if sec not in sections:
            continue
        w(f"# {sec.lower()}")
        latch_internal = {}
        for pre, post, rec, delay, com in sections[sec]:
            (pp, pv), qv = ref(pre), index_name(post)
            receptor = "excitatory" if rec == "exc" else "inhibitory"
            if com == "internal connections of the latch":
                latch_internal.setdefault((where[post][0], receptor), []).append((pv, qv, delay))
                continue
            w(f"connect({pp!r}, {receptor!r}, [({pv}, {qv}, {delay})])   # {com}")
        for (var, receptor), conns in latch_internal.items():
            what = "N1 -> N2 (set), N2 <-> N3 (ring)" if receptor == "excitatory" else "the ring inhibits N1 (no second set)"
            w(f"connect('fsm', {receptor!r}, [" + ", ".join(f"({a}, {b}, {d})" for a, b, d in conns) + f"])   # {var}: {what}")
        w("")
    w("for (pre, receptor), conns in SYNAPSES.items():")
    w('    weight = W_EXC if receptor == "excitatory" else W_INH')
    w('    sim.Projection(inputs if pre == "inputs" else fsm, fsm,')
    w("                   sim.FromListConnector([(i, j, weight, d * DT) for i, j, d in conns]),")
    w("                   synapse_type=sim.StaticSynapse(), receptor_type=receptor)")
    w("")
    w("# ------------------------------------------------------------ run")
    w("# neurons whose spikes are each state: the ring of its latch (N2, N3)")
    w("STATE_NEURONS = {")
    for st in s["states"]:
        w(f"    {st['name']!r}: [" + ", ".join(index_name(n) for n in net.states[st["id"]]) + "],")
    w("}")
    w("done = 0")
    w(f"while done < DURATION:              # in pieces of {RUN_CHUNK_STEPS} steps, as in the application")
    w(f"    n = min({RUN_CHUNK_STEPS}, DURATION - done)")
    w("    sim.run(round(n * DT, 6))       # rounded, or e.g. 163 * 0.9 ms would run one step more")
    w("    done += n")
    w("")
    w("spikes = {}                         # index in fsm -> time steps in which it fires")
    w('for k, train in enumerate(fsm.get_data("spikes").segments[0].spiketrains):')
    w('    idx = int(train.annotations.get("source_index", k))')
    w("    spikes[idx] = sorted(t for t in (int(round(float(x) / DT)) for x in train.magnitude) if t < DURATION)")
    w("active_steps = {}")
    w("for name, ns in STATE_NEURONS.items():")
    w("    active_steps[name] = sorted({t for j in ns for t in spikes.get(j, [])})")
    w('    print(f"{name}: active at steps {active_steps[name]}")')
    if simulation and net.output is not None:
        w(f"output_steps = spikes.get({index_name(net.output)}, [])")
    w("sim.end()")
    if simulation:
        _comparison(w, s, net, inp, duration, slug)
    text = "\n".join(lines) + "\n"
    return dict(ok=True, filename=(f"run_{slug}.py" if simulation else f"pynn_{slug}.py"), text=text)

def _comparison(w, s, net, inp, duration, slug):
    """Simulate tab: compare with the reference automaton and save the results."""
    events = inp["events"]
    ref = run_reference(s, events)
    exp = _expected_state_steps(s, events, ref, duration, net.timing, net.perm)
    initial = next((st["name"] for st in s["states"] if st["initial"]), None)
    out = net.output is not None
    w("")
    w("# ------------------------------------------------------------ comparison with the reference")
    w("# Computed by the application from the reference automaton: the steps in which each")
    w("# state must spike ([first, last] ranges) and the steps of the expected Output spikes.")
    w(f"EVENTS = {[[e, sorted(ev)] for e, ev in events]!r}   # [step, inputs that spike]")
    w("EXPECTED = {")
    for st in s["states"]:
        w(f"    {st['name']!r}: {_ranges(exp[st['id']])!r},")
    w("}")
    if out:
        w(f"EXPECTED_OUTPUT = {[e + net.timing['output_latency'] for e in ref['detections']]!r}")
    w(f"INITIAL_STATE, READY_STEP = {initial!r}, {net.timing['ready_step']}")
    w("")
    w("# a simulator may shift every spike by a constant number of steps: measure it on the")
    w("# initial state, which must become active at READY_STEP")
    w("first = active_steps.get(INITIAL_STATE) or [READY_STEP]")
    w("offset = first[0] - READY_STEP")
    w("missing, extra = {}, {}")
    w("for name, rs in EXPECTED.items():")
    w("    want = {t + offset for a, b in rs for t in range(a, b + 1) if t + offset < DURATION}")
    w("    got = set(active_steps[name])")
    w("    missing[name], extra[name] = sorted(want - got), sorted(got - want)")
    if out:
        w("want = {t + offset for t in EXPECTED_OUTPUT if t + offset < DURATION}")
        w('missing["Output"], extra["Output"] = sorted(want - set(output_steps)), sorted(set(output_steps) - want)')
    w("n_miss = sum(len(v) for v in missing.values())")
    w("n_extra = sum(len(v) for v in extra.values())")
    w('print(f"Time offset: {offset} steps")')
    w("for name in missing:")
    w("    if missing[name] or extra[name]:")
    w('        print(f"{name}: missing spikes at steps {missing[name]}, extra spikes at steps {extra[name]}")')
    w('print("The network behaves exactly like the reference automaton." if n_miss + n_extra == 0')
    w('      else f"Differences with the reference: {n_miss} missing, {n_extra} extra spikes.")')
    w("")
    w("# ------------------------------------------------------------ save the results")
    w("import json")
    w("import os")
    w("")
    w(f'folder = "results_{slug}"')
    w("os.makedirs(folder, exist_ok=True)")
    w('with open(os.path.join(folder, "results.json"), "w") as f:')
    w("    json.dump(dict(dt=DT, duration=DURATION, offset=offset, events=EVENTS, active_steps=active_steps,")
    w("                   missing=missing, extra=extra" + (", output_steps=output_steps" if out else "")
      + ", spikes=spikes), f, indent=1)   # spikes: every neuron, by its index in fsm")
    w("try:")
    w("    import matplotlib")
    w('    matplotlib.use("Agg")')
    w("    import matplotlib.pyplot as plt")
    w("    inputs = {}")
    w("    for step, names in EVENTS:")
    w("        for n in names:")
    w("            inputs.setdefault(n, []).append(step)")
    w(f"    rows = [(n, inputs.get(n, []), None) for n in {s['inputs']!r}]")
    w("    rows += [(n, active_steps[n], EXPECTED[n]) for n in EXPECTED]")
    if out:
        w('    rows.append(("Output", output_steps, [[t, t] for t in EXPECTED_OUTPUT]))')
    w("    fig, ax = plt.subplots(figsize=(12, 0.45 * len(rows) + 1))")
    w("    for k, (name, steps, want) in enumerate(rows):")
    w("        for a, b in want or []:                  # expected activity, in grey")
    w("            ax.fill_between([(a + offset - .5) * DT, (b + offset + .5) * DT], k - .4, k + .4, color=\"#e2e8f0\")")
    w("        bad = set(extra.get(name, []))")
    w("        ax.vlines([t * DT for t in steps], k - .3, k + .3, colors=[\"#c0392b\" if t in bad else \"#334155\" for t in steps], lw=1)")
    w("        ax.vlines([t * DT for t in missing.get(name, [])], k - .3, k + .3, colors=\"#e67e22\", lw=2)")
    w("    ax.set_yticks(range(len(rows)), [r[0] for r in rows])")
    w("    ax.set_ylim(-.5, len(rows) - .5)")
    w("    ax.set_xlim(0, DURATION * DT)")
    w('    ax.set_xlabel("Time (ms)")')
    w('    ax.set_title("Grey: expected. Red: extra spikes. Orange: missing spikes.", fontsize=9, loc="left")')
    w("    fig.tight_layout()")
    w('    fig.savefig(os.path.join(folder, "raster.png"), dpi=130)')
    w("except ImportError:")
    w('    print("matplotlib is not installed: the plot is not saved")')
    w('print("Results saved in", folder)')


def _ranges(steps):
    out = []
    for t in sorted(steps):
        if out and t == out[-1][1] + 1:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out

