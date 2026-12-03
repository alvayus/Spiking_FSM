# Scaling study

Resources and behavior of the networks that the [Spiking FSM builder](../../fsm_snn_app) generates for
two families of FSMs, with n = 2 to 10, in both implementations (pipelined and parallel), in the ideal
simulator and on SpiNNaker.

## Tests

| Family | FSM |
| --- | --- |
| `counter` | n-state cyclic counter (template of the application): each input event with its input advances to the next state |
| `detector` | Detector of a sequence of n symbols over the inputs A and B (ABAB...), which detects overlapping patterns: the start state is always active, each state advances with the next symbol of the sequence and returns to the start otherwise |

* **Resources.** Neurons and synapses (spike sources excluded) and latency of the states, as given by the
  application, for the 2 families · 9 sizes · 2 implementations = 36 networks.
* **Simulation.** Each network receives 3 random sequences of 150 input events (seeds 0, 1 and 2; each
  input spikes in an event with probability 0.6) at exactly the minimum spacing of its implementation
  (3 time steps in the pipelined one, 1 in the parallel one), with a 1 ms time step: 108 runs. Every run
  is exactly what the Simulate tab of the application runs (`fsm_snn.pipeline.run`), with manual input
  spikes.

A run passes if the comparison of the application with the reference automaton finds no differences
and, on SpiNNaker, every neuron gives exactly the same spikes as in the ideal simulator.

## Results

All the 108 runs pass in both simulators, and every neuron gives exactly the same spikes on SpiNNaker as
in the ideal simulator. In all these networks, the states are set 5 time steps after each input event.
Growth per additional state (counter) or symbol (detector):

| Family | Pipelined | Parallel |
| --- | --- | --- |
| `counter` | 5 neurons and 15 synapses | 7 neurons and 27 synapses |
| `detector` | 6.25 neurons and 18.5 synapses on average | 9.25 neurons and 42.5 synapses on average |

![Neurons and synapses against n](results/scaling.png)

The runs on SpiNNaker were made through the application on 2 December 2026 (SpiNN-3 board, Python 3.10,
sPyNNaker 7.3.0, PyNN 0.12.4), and those of the ideal simulator with this script on 3 December 2026;
both are in `results/scaling.jsonl`, one line per run (`family`, `n`, `arch`, `seed`, `simulator`,
`neurons`, `synapses`, `state_latency`, `spacing`, number of `events`, `steps` and `spikes`,
`reference_ok` and `differing` neurons on SpiNNaker).

## Repeat the tests

From the root folder of the repository, with the packages of the application and a SpiNNaker board
configured in `.spynnaker.cfg`:

```
.venv\Scripts\python evaluation/scaling/scaling.py run new_results      # about 15 minutes
.venv\Scripts\python evaluation/scaling/scaling.py run new_results --ideal
.venv\Scripts\python evaluation/scaling/scaling.py summary            # results in results/
.venv\Scripts\python evaluation/scaling/scaling.py figure new_results new_results/scaling.png
```

With `--ideal`, the test needs neither SpiNNaker nor any package (Python 3.9 or later); `figure` needs
matplotlib. A number after the folder limits the runs; an interrupted test continues with the same
command. The archived results are never overwritten.
