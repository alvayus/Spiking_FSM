"""Compares fsm_resources.py with the networks (neurons and synapses of each one):

  general calculation   the 1000 networks of ../fsm_validation (500 FSMs, as they were validated in
                        the ideal simulator and on SpiNNaker, read from their archive), and generated
                        networks: scaling study, designs, built-in machines and larger random machines
  equations             1000 generated networks per implementation, from different random FSMs that
                        meet the conditions of the equations, selected regardless of the result:
                        500 deterministic and 500 non-deterministic (pipelined), and 1000
                        deterministic (parallel)

No SpiNNaker board or packages are needed. It takes less than a minute.
Usage: python check_resources.py        (exit code: 0 all exact, 1 otherwise)"""
import glob
import gzip
import itertools
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "fsm_validation"))
sys.path.insert(0, HERE)
from fsm_resources import ARCHS, APP, equations, formula  # noqa: E402
from random_fsms import random_machine  # noqa: E402
from fsm_snn import spec as SP  # noqa: E402
from fsm_snn.builder import build  # noqa: E402
from fsm_snn.spec import OFF, ON, normalise, validate  # noqa: E402


def detector(seq):
    """Overlapping detector of a sequence over A and B (symbol = that input alone): the start
    state is always active, P_k advances on the next symbol and returns to the start otherwise."""
    n = len(seq); other = {"A": "B", "B": "A"}
    st = [dict(id=f"s{k}", name="Start" if k == 0 else "Detected" if k == n else f"P{k}",
               initial=(k == 0), accepting=(k == n)) for k in range(n + 1)]
    tr = [dict(id=f"t{k}", **{"from": f"s{k}", "to": f"s{k+1}"}, options=[{c: ON, other[c]: OFF}])
          for k, c in enumerate(seq)]
    tr += [dict(id=f"f{k}", **{"from": f"s{k}", "to": "s0"}, options=[{other[c]: ON}])
           for k, c in enumerate(seq) if k > 0]
    tr += [dict(id="d", **{"from": f"s{n}", "to": "s0"}, options=[{"A": ON}, {"B": ON}])]
    return normalise(dict(name=f"detector {seq}", inputs=["A", "B"], states=st, transitions=tr))


def larger(rng):
    I, n = rng.randint(1, 6), rng.randint(1, 9)
    ins = [chr(65 + k) for k in range(I)]
    st = [dict(id=f"s{k}", name=f"S{k}", initial=k == 0 or rng.random() < 0.1, accepting=rng.random() < 0.2) for k in range(n)]
    tr = []
    for k in range(rng.randint(1, 3 * n)):
        opts = [{i: rng.choice([ON, OFF]) for i in rng.sample(ins, rng.randint(0 if rng.random() < .1 else 1, I))}
                for _ in range(rng.randint(1, 3))]
        tr.append(dict(id=f"t{k}", **{"from": f"s{rng.randrange(n)}", "to": f"s{rng.randrange(n)}"}, options=opts))
    return dict(name="r", inputs=ins, states=st, transitions=tr)


def random_dfa(rng):
    """Deterministic machine: each state splits the input symbols with a decision tree."""
    I, n = rng.randint(1, 5), rng.randint(2, 8)
    ins = [chr(65 + k) for k in range(I)]
    tr = []
    for q in range(n):
        leaves = [{}]
        for _ in range(rng.randint(0, 4)):
            k = rng.randrange(len(leaves))
            free = [i for i in ins if i not in leaves[k]]
            if free:
                i = rng.choice(free)
                l = leaves.pop(k)
                leaves += [dict(l, **{i: ON}), dict(l, **{i: OFF})]
        rng.shuffle(leaves)
        for j, l in enumerate(leaves[:rng.randint(1, len(leaves))]):
            to = (q + 1) % n if j == 0 else rng.randrange(n)
            tr.append(dict(id=f"t{q}_{j}", **{"from": f"s{q}", "to": f"s{to}"}, options=[l]))
    return dict(name="dfa", inputs=ins, transitions=tr,
                states=[dict(id=f"s{k}", name=f"S{k}", initial=k == 0, accepting=False) for k in range(n)])


def noacc(m):
    return dict(m, states=[dict(x, accepting=False) for x in m["states"]])


def is_det(m):
    s = normalise(m)
    if sum(bool(x["initial"]) for x in s["states"]) != 1:
        return False
    for q in (x["id"] for x in s["states"]):
        ts = [t for t in s["transitions"] if t["from"] == q]
        for bits in itertools.product((OFF, ON), repeat=len(s["inputs"])):
            ev = dict(zip(s["inputs"], bits))
            to = {t["to"] for t in ts if any(all(ev[i] == v for i, v in o.items() if v in (ON, OFF)) for o in t["options"])}
            if ON in bits and len(to) > 1:
                return False
    return True


def sample(gen, seed, n, arch, keep):
    """``n`` different FSMs to which the equations apply, whatever their result."""
    rng, out, seen = random.Random(seed), [], set()
    while len(out) < n:
        m = gen(rng)
        key = json.dumps({k: m[k] for k in ("inputs", "states", "transitions")}, sort_keys=True)
        if key in seen or validate(normalise(dict(m, architecture=arch)))[0] or not keep(m) or equations(m, arch) is None:
            continue
        seen.add(key)
        out.append(m)
    return out


def size(net):
    return len(net.neurons), len(net.conns)


def report(title, pairs):
    """pairs: (calculated, network) sizes. Prints the result; returns whether all are exact."""
    pairs = list(pairs)
    exact = sum(a == b for a, b in pairs)
    print(f"  {title}: exact in {exact} of {len(pairs)}", *[x for x in pairs if x[0] != x[1]][:3], flush=True)
    return exact == len(pairs)


def general(m, arch):
    return formula(dict(m, architecture=arch))


def by_equations(m, arch):
    e = equations(m, arch)
    return e["N"], e["S"]


def main():
    ok = True
    print("General calculation")
    with gzip.open(os.path.join(ROOT, "fsm_validation", "results", "random_fsms_networks.jsonl.gz"), "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for arch in ARCHS:
        ok &= report(f"validated networks, {arch}", (
            (general(r["fsm"], arch), (len(r["network"]["neurons"]), len(r["network"]["conns"])))
            for r in rows if r["arch"] == arch))
    designs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(APP, "designs", "*.json")))]
    rng = random.Random(99)
    for title, specs in (("scaling study", [SP.template_counter(n) for n in range(2, 11)]
                          + [detector(("AB" * n)[:n]) for n in range(2, 11)]),
                         ("designs and built-in machines", designs + [
                             SP.template_simple(), SP.template_detector(), SP.template_counter(5), SP.template_sequence("ABBA")]),
                         ("larger random machines", [larger(rng) for _ in range(200)])):
        for arch in ARCHS:
            ok &= report(f"{title}, {arch}", ((general(m, arch), size(build(dict(m, architecture=arch)))) for m in specs))

    print("Equations")
    for arch, title, gen, seed, n, keep in (
            ("pipelined", "deterministic", random_dfa, 101, 500, is_det),
            ("pipelined", "non-deterministic", lambda g: noacc(random_machine(g)), 102, 500, lambda m: not is_det(m)),
            ("parallel", "deterministic", random_dfa, 103, 1000, is_det)):
        ok &= report(f"{title} FSMs, {arch}", (
            (by_equations(m, arch), size(build(dict(m, architecture=arch)))) for m in sample(gen, seed, n, arch, keep)))
    print("RESULT:", "all exact" if ok else "NOT EXACT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
