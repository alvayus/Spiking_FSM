# Perturbed input spike trains

Behavior of the networks that the [Spiking FSM builder](../../fsm_snn_app) generates for the pattern
detector of the paper (complex case), in both implementations (pipelined and parallel), when the input
spike trains are perturbed, in the ideal simulator and on SpiNNaker.

## Tests

* **Corpus.** The `planted` test of [`pattern_detection`](../pattern_detection): the 192 possible target
  patterns and the 776 possible near-miss distractors, in the same order (seed 7), i.e., 3871 input events
  and 7715 input spikes, with one input event every 7 time steps.
* **Perturbations.** Each input spike is perturbed independently, in one of three ways:

  | Perturbation | Levels |
  | --- | --- |
  | Jitter: its time is shifted by a random integer number of time steps in [-J, J] | J = 1, 2 and 3, up to the minimum spacing of the pipelined implementation. With 7 = 2 · 3 + 1 time steps between events, the spikes of consecutive events never reach the same time step |
  | Missing spikes: it is removed with probability p | p = 0.01 and 0.05, i.e., 1 and 5 % of the input spikes |
  | Spurious spikes: spikes are added at random time steps and inputs | The same proportions, p = 0.01 and 0.05: each input spikes in each time step with the probability that adds, on average, 1 or 5 % of the input spikes |

  Each perturbation is applied with 3 seeds (1, 2 and 3), and the unperturbed corpus is run once: 22 cases per implementation, i.e., 44 runs
  per simulator.
* **Measures.**
  * Implementation: whether the network detects exactly what the reference automaton detects with the
    perturbed spike trains, i.e., the input that the network actually receives, and whether the comparison
    of the application with the reference automaton finds no differences.
  * Task: how many of the 192 target patterns of the unperturbed corpus are still detected (a detection
    within J time steps of the last event of the pattern) and how many other detections there are.

  A detection is a spike, 4 time steps after an input event, of an AND gate of the transition to the state
  Detected.
* **Simulation.** Every run is exactly what the Simulate tab of the application runs
  (`fsm_snn.pipeline.run`), with the design `designs/pattern_detector.json`, manual input spikes and a
  1 ms time step. On SpiNNaker, every neuron must also give exactly the same spikes as in the ideal
  simulator.

## Results

Every neuron gives exactly the same spikes on SpiNNaker as in the ideal simulator in the 44 runs, so the results below are the same in both (mean of the 3 seeds). The parallel implementation detects exactly what the reference automaton detects with the perturbed spike trains in every run, and so does the pipelined one whenever its minimum spacing of 3 time steps is respected, i.e., with missing spikes: jitter and spurious spikes create input events closer than that, which the pipelined implementation does not support. The detections of the task fall because the perturbed input is a different input sequence: the target pattern requires B and C in the same time step, so a jitter that separates them breaks it even for the reference automaton.

| Perturbation | Network | Events closer than the minimum spacing | Same detections as the reference automaton | Target patterns detected (of 192) | Other detections |
| --- | --- | --- | --- | --- | --- |
| None | Pipelined | 0.0 | 1 of 1 | 192.0 (100 %) | 0.0 |
| None | Parallel | 0.0 | 1 of 1 | 192.0 (100 %) | 0.0 |
| Jitter, J = 1 | Pipelined | 2203.7 | 0 of 3 | 52.7 (27 %) | 35.7 |
| Jitter, J = 1 | Parallel | 0.0 | 3 of 3 | 24.7 (13 %) | 28.3 |
| Jitter, J = 2 | Pipelined | 2293.0 | 0 of 3 | 23.3 (12 %) | 18.7 |
| Jitter, J = 2 | Parallel | 0.0 | 3 of 3 | 16.3 (9 %) | 20.3 |
| Jitter, J = 3 | Pipelined | 2640.3 | 0 of 3 | 11.7 (6 %) | 16.3 |
| Jitter, J = 3 | Parallel | 0.0 | 3 of 3 | 11.3 (6 %) | 16.7 |
| Missing spikes, p = 0.01 | Pipelined | 0.0 | 3 of 3 | 182.7 (95 %) | 3.0 |
| Missing spikes, p = 0.01 | Parallel | 0.0 | 3 of 3 | 182.7 (95 %) | 3.0 |
| Missing spikes, p = 0.05 | Pipelined | 0.0 | 3 of 3 | 160.0 (83 %) | 14.3 |
| Missing spikes, p = 0.05 | Parallel | 0.0 | 3 of 3 | 160.0 (83 %) | 14.3 |
| Spurious spikes, p = 0.01 | Pipelined | 47.7 | 0 of 3 | 189.7 (99 %) | 4.7 |
| Spurious spikes, p = 0.01 | Parallel | 0.0 | 3 of 3 | 186.7 (97 %) | 4.3 |
| Spurious spikes, p = 0.05 | Pipelined | 239.3 | 0 of 3 | 182.3 (95 %) | 22.0 |
| Spurious spikes, p = 0.05 | Parallel | 0.0 | 3 of 3 | 170.0 (89 %) | 20.0 |

The runs were made with this script on 3 December 2026 (SpiNN-3 board, Python 3.10, sPyNNaker 7.3.0, PyNN 0.12.4); `results/input_perturbation.jsonl` has one line per run (`perturbation`, `level`, `seed`, `arch`, `simulator`, `spacing`, number of `input_spikes` and `events`, `closer_than_minimum`, `targets`, `detected`, `other_detections`, `reference_detections`, `network_detections`, `same_as_reference`, `app_ok`, `spikes` and, on SpiNNaker, `differing` neurons).

## Repeat the tests

From the root folder of the repository, with the packages of the application and a SpiNNaker board
configured in `.spynnaker.cfg`:

```
.venv\Scripts\python evaluation/input_perturbation/input_perturbation.py run new_results          # about 1 hour
.venv\Scripts\python evaluation/input_perturbation/input_perturbation.py run new_results --ideal  # about 15 seconds
.venv\Scripts\python evaluation/input_perturbation/input_perturbation.py summary                # results in results/
```

With `--ideal`, the test needs neither SpiNNaker nor any package (Python 3.9 or later). An interrupted test
continues with the same command. The archived results are never overwritten.
