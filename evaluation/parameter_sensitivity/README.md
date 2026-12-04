# Sensitivity to the parameters

Region of the neuron and synapse parameters in which the networks that the
[Spiking FSM builder](../../fsm_snn_app) generates for the complex case of the paper keep their
Boolean behavior on SpiNNaker, in both implementations (pipelined and parallel). The region is first
deduced from the equations of sPyNNaker and then checked with simulations on SpiNNaker.

## Conditions deduced from the equations of sPyNNaker

### Equations

In each time step `dt`, sPyNNaker 7.3.0 updates the neuron model of Table 1 of the paper
(`IF_curr_exp`) as follows (`neuron_impl_standard.h`, `synapse_types_exponential_impl.h`,
`neuron_model_lif_impl.h` and `threshold_type_static.h` in its source code):

1. Each spike that arrives through a synapse of weight `w` adds `w * tau_syn / dt * (1 - exp(-dt / tau_syn))`
   to its synaptic current, `I_E` or `I_I`, where `tau_syn` is `tau_syn_E` or `tau_syn_I`.
2. The membrane potential is updated as `V = alpha - exp(-dt / tau_m) * (alpha - V)`, where
   `alpha = v_rest + tau_m / cm * (I_E - I_I)`. During a refractory period, `V` is not updated.
3. The neuron fires if `V >= v_thresh`. Then `V = v_reset`, which is equal to `v_rest`, and the neuron is
   refractory for `ceil(tau_refrac / dt)` time steps.
4. Each synaptic current is multiplied by `exp(-dt / tau_syn)`.

Therefore, a neuron at rest that receives one spike through a synapse of weight `w` changes its membrane
potential in that time step by:

```
dV(w, tau_syn) = w * tau_m / cm * tau_syn / dt * (1 - exp(-dt / tau_syn)) * (1 - exp(-dt / tau_m))
```

At the operating point (the parameters of Table 1, weights of 1 nA and `dt` = 1 ms), `dV` is about
0.1 mV. Below, `dV_E = dV(w_exc, tau_syn_E)`, `dV_I = dV(w_inh, tau_syn_I)`, and `threshold` is
`v_thresh - v_rest`.

### Inputs of each neuron

The command `model` counts the spikes that each neuron receives in each time step, in the ideal
simulation of the inputs described below:

| | Pipelined | Parallel |
| --- | --- | --- |
| Delay of every synapse | 1 time step | 1 time step |
| Spikes through excitatory synapses in one time step | At most 1 | At most 1 |
| Spikes through inhibitory synapses in one time step | At most 4 | At most 6 |
| Spikes through inhibitory synapses in the time step before a spike (`k`) | At most 1 | At most 4 |
| Spikes of a neuron in consecutive time steps | Never | 37914 times |

In both implementations, a neuron fires if and only if it receives a spike through an excitatory synapse
and none through inhibitory synapses.

### Conditions

1. A neuron fires when it receives a spike through an excitatory synapse and none through inhibitory
   synapses: `dV_E >= threshold`.
2. A single spike through an inhibitory synapse prevents it. More spikes through inhibitory synapses can
   only decrease the membrane potential: `dV_E - dV_I < threshold`.
3. After a neuron fires, its membrane potential is reset, but what remains of the excitatory current in
   the next time step does not make it fire again: `dV_E * exp(-dt / tau_syn_E) < threshold`.
4. What remains, in the membrane and in the inhibitory current, of the `k` spikes received through
   inhibitory synapses in the previous time step does not prevent a neuron from firing:
   `dV_E - k * dV_I * (exp(-dt / tau_syn_I) + exp(-dt / tau_m)) >= threshold`.

To check a set of parameters, compute `dV_E` and `dV_I` and evaluate the four inequalities. At the
operating point, `dV_E = dV_I = 0.1` mV and all the exponentials are `exp(-10) = 4.5e-5`, so:
`0.1 >= 0.09`, `0 < 0.09`, `4.5e-6 < 0.09` and `0.1 - 4 * 0.1 * 9e-5 = 0.1 >= 0.09`.

In addition, any `tau_refrac > 0` gives at least one refractory time step, so a neuron cannot fire in two
consecutive time steps. This should break the parallel implementation, in which some neurons fire in
consecutive time steps, but not the pipelined one as long as `tau_refrac <= dt`, since its neurons never
do so, not even the two ring neurons of each latch (N2 and N3), which fire alternately to keep the state.
With `tau_refrac > dt`, there would be at least two refractory time steps, and the latches of the
pipelined implementation would also lose their state.

Since the parameters are not independent, the region in which the Boolean behavior is preserved is the
one given by the four inequalities together. It only depends on the parameters through `dV_E / threshold`,
`dV_I / threshold` and the exponentials. With time constants that are short compared with `dt`, the
exponentials are negligible and the region is `threshold <= dV_E < threshold + dV_I`: a spike through an
excitatory synapse is enough to make a neuron fire, but not if a spike through an inhibitory synapse
arrives at the same time. Conditions 3 and 4 only add limits with long time constants.

As a reference, changing one parameter at a time while the others keep their values at the operating
point, the conditions give these intervals:

| Parameter | Operating point | Deduced region | Limits given by |
| --- | --- | --- | --- |
| `threshold` | 0.09 mV | 4.5e-6 to 0.1 mV | Conditions 3 and 1 |
| `w_exc` | 1 nA | 0.9 to 1.9 nA | Conditions 1 and 2 |
| `w_inh` | 1 nA | Over 0.1 nA | Condition 2 |
| `tau_syn` | 0.1 ms | 0.09 to 0.59 ms | Conditions 1 and 3 |
| `tau_m` | 0.1 ms | Over 0.09 ms (pipelined), 0.09 to 0.63 ms (parallel) | Condition 1, and condition 4 with `k` = 4 |

## Tests

* **Inputs.** The test `sequences` of [`pattern_detection/`](../pattern_detection), i.e., the 3375
  possible sequences of three input symbols, each exactly once (3377 input events). The input events
  are at the minimum spacing: 3 time steps (pipelined) or 1 (parallel).
* **Simulation.** Every simulation is exactly what the Simulate tab of the application runs
  (`fsm_snn.pipeline.run`), with the design `pattern_detector.json`, a 1 ms time step and one network
  at a time. For the mismatch, the weights are multiplied by their random factors just before they
  are sent to SpiNNaker.
* **Criterion.** The Boolean behavior is preserved if every neuron gives exactly the same spikes as in
  the ideal simulator. This simulator does not use these parameters: it only gives the expected spikes.

| Test | What changes | Runs |
| --- | --- | --- |
| Operating point | Nothing | 2 networks = 2 |
| `sweep` | One parameter at a time, from 5 % to 200 % of its value in increments of 5 % (40 values), and from 300 % to 1000 % in increments of 100 % (8 values), because `w_inh`, `tau_syn` and `tau_m` still preserve the Boolean behavior at 200 %. 100 % is the operating point, so there are 47 other values | 5 parameters · 47 values · 2 networks = 470 |
| `pairs` | The pairs of parameters that appear together in the conditions: `threshold` and `w_exc`, `w_exc` and `w_inh`, and `threshold` and `tau_syn`, with 50, 75, 100, 150 and 200 %, and `tau_syn` and `tau_m`, with 100, 200, 300, 400 and 500 %, since these two can only be increased according to `sweep`. The combinations with 100 % are already in `sweep`, so there are 16 new ones per pair | 4 pairs · 16 combinations · 2 networks = 128 |
| `corners` | The seven parameters that can be scaled, `cm`, `tau_m`, `tau_syn_E`, `tau_syn_I`, `threshold`, `w_exc` and `w_inh`, each one at 50 % or 200 %, in every combination: the 2^7 corners of the region of `pairs` | 128 corners · 2 networks = 256 |
| `random` | The same seven parameters at once, each one drawn at random, on a logarithmic scale, between 10 % and 1000 % of its value (rounded to 0.01 %; seed 2026 for the pipelined network and 2027 for the parallel one). Before simulating them, the conditions classify the combinations into four groups: inside the region, outside it because of conditions 1 or 2, outside it because of conditions 3 or 4, and near a limit (some condition at less than 5 % of `threshold` from its limit). Combinations are drawn until each implementation has 25 of each group, since otherwise most would lie outside the region | 4 groups · 25 combinations · 2 networks = 200 |
| `refrac` | `tau_refrac` (0 in Table 1) from 10 % to 100 % of the time step, in increments of 10 % | 10 values · 2 networks = 20 |
| `mismatch` | The weight of each synapse is multiplied by a different random factor, from a Gaussian distribution of mean 1. There are 8 standard deviations: from 1 to 5 % in increments of 1 %, to find where the Boolean behavior starts to fail with the threshold of Table 1, and then 10, 15 and 20 %, up to the coefficient of variation of Dynap-SE. There are 10 seeds (0 to 9), so the preserved fraction is given in steps of 10 %, and 2 thresholds: that of Table 1 (0.09 mV) and 0.05 mV, close to the middle of its region. Negative factors are replaced by 0 | 8 deviations · 10 seeds · 2 thresholds · 2 networks = 320 |

In total, there are 1396 runs. The parameters of `sweep` and `pairs` are:

| Name | Parameter | 100 % |
| --- | --- | --- |
| `threshold` | `v_thresh - v_rest` | 0.09 mV |
| `w_exc` | Weight of the excitatory synapses | 1 nA |
| `w_inh` | Weight of the inhibitory synapses | 1 nA |
| `tau_syn` | `tau_syn_E` and `tau_syn_I`, always with the same value | 0.1 ms |
| `tau_m` | `tau_m`, with the same capacitance | 0.1 ms |

## Results (1 to 3 December 2026)

The 1396 runs finished without errors (SpiNN-3 board, Python 3.10, sPyNNaker 7.3.0, PyNN 0.12.4).

### One parameter at a time

Lowest and highest tested values that preserve the Boolean behavior. It is also preserved in all the
tested values between them, and in none of the others:

| Parameter | Deduced region | Pipelined | Parallel |
| --- | --- | --- | --- |
| `threshold` | 4.5e-6 to 0.1 mV | 5 % to 110 % (0.0045 to 0.099 mV) | 5 % to 110 % (0.0045 to 0.099 mV) |
| `w_exc` | 0.9 to 1.9 nA | 95 % to 185 % (0.95 to 1.85 nA) | 95 % to 185 % (0.95 to 1.85 nA) |
| `w_inh` | Over 0.1 nA | 15 % to 1000 % (0.15 to 10 nA) | 15 % to 1000 % (0.15 to 10 nA) |
| `tau_syn` | 0.09 to 0.59 ms | 95 % to 500 % (0.095 to 0.5 ms) | 95 % to 500 % (0.095 to 0.5 ms) |
| `tau_m` | Over 0.09 ms (pipelined), 0.09 to 0.63 ms (parallel) | 95 % to 1000 % (0.095 to 1 ms) | 95 % to 500 % (0.095 to 0.5 ms) |

Each limit is between one of these values and the next one tested, except for 5 % and 1000 %, which are
the lowest and highest values tested. The upper limit of `tau_m` in the parallel implementation is
between 0.5 and 0.6 ms, slightly below the deduced one (see below).

### Two parameters at a time

`#` preserved, `.` not preserved (values in %; the same in both implementations unless shown):

```
threshold (rows) and w_exc (columns)     w_exc (rows) and w_inh (columns)
       50  75 100 150 200                       50  75 100 150 200
  50    #   #   #   .   .                  50    .   .   .   .   .
  75    .   #   #   #   .                  75    .   .   .   .   .
  100   .   .   #   #   .                  100   #   #   #   #   #
  150   .   .   .   #   #                  150   .   #   #   #   #
  200   .   .   .   .   #                  200   .   .   .   #   #

threshold (rows) and tau_syn (columns)   tau_syn (rows) and tau_m (columns)
       50  75 100 150 200                       100 200 300 400 500
  50    #   #   #   #   #                  100   #   #   #   #   #
  75    .   #   #   #   #                  200   #   #   #   #   #
  100   .   .   #   #   #                  300   #   #   #   #   #
  150   .   .   .   #   #                  400   #   #   #   .   .   (parallel: # # . . .)
  200   .   .   .   .   #                  500   #   .   .   .   .
```

### All the parameters at once and refractory period

* `corners`: the Boolean behavior is preserved in 35 of the 128 corners in the pipelined implementation
  and in 34 in the parallel one. The conditions give the same result as SpiNNaker in all 256.
* `random`: in each group, the Boolean behavior is preserved in these combinations, out of 25:

  | Implementation | Inside the region | Outside (conditions 1 or 2) | Outside (conditions 3 or 4) | Near a limit |
  | --- | --- | --- | --- | --- |
  | Pipelined | 24 | 0 | 0 | 5 (conditions: 7) |
  | Parallel | 24 | 0 | 0 | 5 (conditions: 8) |

  None of the combinations outside the region preserves the Boolean behavior. The conditions give the
  same result as SpiNNaker in 193 of the 200 (see below).
* `refrac`: it is preserved with every `tau_refrac` in the pipelined implementation and with none in the
  parallel one, as deduced.

### Comparison with the conditions and the equations

The command `model` applies the equations above, in floating point, to the same networks and inputs, and
evaluates the conditions for each of the 1076 runs without mismatch:

| | Same result as SpiNNaker |
| --- | --- |
| Equations of sPyNNaker | 1074 of 1076 (same number of neurons whose spikes differ in 1069) |
| Conditions | 1063 of 1076 (870 of the 876 systematic runs and 193 of the 200 random ones) |

* The 2 runs in which the equations differ (pipelined, `w_exc` at 190 % and `w_inh` at 10 %) lie exactly
  on the limit of condition 2, `dV_E - dV_I = threshold`. Their result depends on the rounding of the
  fixed-point arithmetic of SpiNNaker.
* The conditions fail in these 2 runs, in the same 2 runs of the parallel implementation, and in 2 parallel
  networks with long time constants (`tau_m` at 600 %, and `tau_syn` at 400 % with `tau_m` at 300 %). In
  those, what remains of the spikes received through inhibitory synapses over several time steps adds
  up, while condition 4 only considers the previous time step. The equations give the right result in
  both.
* In the random combinations, the conditions fail in 7 runs, all of which they predict as preserved. 2 of
  them lie at less than 1 % of `threshold` from a limit. The other 5 have a time constant of at least
  0.38 ms (`tau_m` at 379 % and 955 %, `tau_syn_E` at 853 %, 936 % and 967 %), so, again, what remains of
  the spikes received over several time steps adds up. The equations give the right result in all 200.
* Considering all the runs, the conditions only fail when some time constant is longer than 0.35 ms
  (0.35 `dt`) or some condition is at less than 1 % of `threshold` from its limit. For longer time
  constants, a set of parameters can be checked with the equations (command `model`).
* No run preserves the Boolean behavior if the conditions predict the opposite: they are necessary.

### The region as a whole

The command `figure` draws the random combinations in the plane `(dV_E / threshold, dV_I / threshold)`,
where conditions 1 and 2 define the shaded region, whatever the parameters that were changed. Every
combination that preserves the Boolean behavior lies inside it, and none of those outside it does. The
squares are combinations inside it that do not meet condition 3 or 4. The crosses inside it are the 7
combinations that meet the four conditions but do not preserve the Boolean behavior (see above): what
remains of the spikes received over several time steps adds up, because some condition is very close to
its limit or some time constant is long.

![Random combinations in the plane of conditions 1 and 2](results/region.png)

### Weight mismatch

Networks that preserve the Boolean behavior, out of 10:

| Threshold | Network | 1 % | 2 % | 3 % | 4 % | 5 % | 10 % | 15 % | 20 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.09 mV (Table 1) | Pipelined | 10 | 10 | 9 | 8 | 2 | 0 | 0 | 0 |
| 0.09 mV (Table 1) | Parallel | 10 | 10 | 8 | 6 | 1 | 0 | 0 | 0 |
| 0.05 mV | Pipelined | 10 | 10 | 10 | 10 | 10 | 10 | 6 | 1 |
| 0.05 mV | Parallel | 10 | 10 | 10 | 10 | 10 | 10 | 5 | 1 |

Conditions 1 and 2 leave a margin of 10 % of `dV_E` with the threshold of Table 1, and of about 50 %
with 0.05 mV. These values are for the networks on SpiNNaker. They are not the tolerance to mismatch of
Dynap-SE, which has different circuits and needs other parameters.

## Files

| File | Content |
| --- | --- |
| `parameter_sensitivity.py` | Script that runs the tests, shows their results, compares them with the conditions and the equations, and draws the region |
| `results/parameter_sensitivity.jsonl` | Result of each run (one line per run) |
| `results/region.png` | Figure of the command `figure` |

Fields of `parameter_sensitivity.jsonl`:

| Field | Meaning |
| --- | --- |
| `test`, `arch` | Test (`table1` is the operating point) and implementation |
| `parameter`, `percentage`, `value` | In `sweep`, the parameter that changes, its value as a percentage of the operating point, and its value (mV, nA or ms). In `refrac`, `tau_refrac` and its value as a percentage of the time step |
| `parameters`, `percentages`, `values` | In `pairs`, `corners` and `random`, the parameters that change, their percentages and, in `pairs`, their values |
| `group` | In `random`, the group given by the conditions |
| `threshold`, `sigma`, `seed` | In `mismatch`, the threshold (mV), the standard deviation (%) and the seed |
| `differing` | Number of neurons whose spikes differ from those of the ideal simulator. If it is 0, the Boolean behavior is preserved |
| `TP`, `FP`, `FN` | True and false positives and false negatives of the pattern detection, out of 192 target patterns |
| `spikes`, `wall_s` | Total number of spikes, and duration of the run, including loading the network (s) |
| `error` | Only if the run failed (none in these results) |

## Repeat the tests

Download the whole repository, because the script uses the application in `fsm_snn_app/` and the inputs
of `evaluation/pattern_detection/`, and open a terminal in its root folder. These tests need a SpiNNaker
board, configured in `.spynnaker.cfg` as usual for sPyNNaker, and the packages of the application. They
take about 5 hours on a SpiNN-3 board. On Windows:

```
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -r fsm_snn_app/requirements-optional.txt
cd evaluation/parameter_sensitivity
..\..\.venv\Scripts\python parameter_sensitivity.py run new/results.jsonl
```

For a quick check, add the maximum number of runs: `run new/results.jsonl 10`. The results can be shown
without SpiNNaker, and compared with the conditions and the equations of sPyNNaker (about a minute)
without a board:

```
..\..\.venv\Scripts\python parameter_sensitivity.py summary                    # results in results/
..\..\.venv\Scripts\python parameter_sensitivity.py summary new/results.jsonl  # results of your test
..\..\.venv\Scripts\python parameter_sensitivity.py model                      # results in results/
..\..\.venv\Scripts\python parameter_sensitivity.py figure new/results.jsonl new/region.png
```

* An interrupted test continues with the same command. To stop it safely between two runs, create a
  file called `STOP` next to its results, and delete it before continuing.
* Errors are saved and never retried. The test stops after 5 errors in a row.
* The archived results are never overwritten.
* Exit code of `run`: 0 if all the runs finish (even if the Boolean behavior is lost in some of them).
  The other codes are listed by running the script without arguments.
