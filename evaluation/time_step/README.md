# Different simulation time steps

Behavior of the networks that the [Spiking FSM builder](../../fsm_snn_app) generates for the two test
cases of the paper with different simulation time steps, in both implementations (pipelined and
parallel), in the ideal simulator and on SpiNNaker.

To simulate with a time step `dt` (ms), the application multiplies `tau_m`, `tau_refrac`, `tau_syn_E`,
`tau_syn_I` and `cm` of Table 1 of the paper by `dt`, so every neuron still returns to rest within one time
step and a spike changes the membrane potential by the same amount. Below 1 ms, SpiNNaker runs
`ceil(1 / dt)` times slower than real time.

## Tests

| Test | Design | Time steps | Input events |
| --- | --- | --- | --- |
| `simple` | `simple_FSM.json` | 64: 0.1 to 1 ms in increments of 0.1 ms, 2 to 10 ms in increments of 1 ms and 12 to 100 ms in increments of 2 ms | 40 random events (seed 2; each input spikes in an event with probability 0.5), with a random spacing from the minimum of each implementation to 5 time steps |
| `complex` | `pattern_detector.json` | 9: 0.1, 0.2, 0.5, 1, 2, 5, 10, 50 and 100 ms | 120 events at exactly the minimum spacing. Every 8 events, the target pattern A > (C or D) > (B and C) is planted, half of the times overlapping with the next one (A is added to its second event); the other events are random (seed 4) |

* **Simulation.** Every run is exactly what the Simulate tab of the application runs
  (`fsm_snn.pipeline.run`), with manual input spikes (ms) and the time step of the test. The input events
  are the same for every time step, counted in time steps. The minimum spacing is 3 time steps
  (pipelined) or 1 (parallel), so in the parallel implementation of `complex` with `dt` = 0.1 ms the
  input events arrive at 10 kHz.
* **Detection** (`complex`). A spike of an AND gate of the transition to the state Detected, 4 time steps
  after the last event of the pattern. The detections must be those of the reference automaton.

A run passes if the comparison of the application with the reference automaton finds no differences
and, on SpiNNaker, every neuron gives exactly the same spikes, in time steps, as in the ideal simulator.

## Results

All the runs pass (146 per simulator): in every test, implementation and time step, every neuron gives
exactly the same spikes on SpiNNaker as in the ideal simulator, and, in `complex`, the 17 detections of
the reference automaton are obtained, with no other detections.

| Test | Network | Time steps | Input events | Ideal | SpiNNaker |
| --- | --- | --- | --- | --- | --- |
| `simple` | Pipelined | 64 | 40 | All pass | All pass |
| `simple` | Parallel | 64 | 40 | All pass | All pass |
| `complex` | Pipelined | 9 | 120 | All pass, 17 detections | All pass, 17 detections |
| `complex` | Parallel | 9 | 120 | All pass, 17 detections | All pass, 17 detections |

The runs on SpiNNaker were made through the application on 2 December 2026 (SpiNN-3 board, Python 3.10,
sPyNNaker 7.3.0, PyNN 0.12.4), and those of the ideal simulator with this script on 3 December 2026;
both are in `results/time_step.jsonl`, one line per run (`test`, `arch`, `dt`, `simulator`, number of
`events`, `steps`, `neurons` and `spikes`, `reference_ok`, `differing` neurons on SpiNNaker and, in
`complex`, `expected_detections`, `detections` and `false_detections`).

## Repeat the tests

From the root folder of the repository (the script uses the application in `fsm_snn_app/`), with the
packages of the application and a SpiNNaker board configured in `.spynnaker.cfg`:

```
.venv\Scripts\python evaluation/time_step/time_step.py run new_results      # about 15 minutes
.venv\Scripts\python evaluation/time_step/time_step.py run new_results --ideal
.venv\Scripts\python evaluation/time_step/time_step.py summary            # results in results/
```

With `--ideal`, the test needs neither SpiNNaker nor any package (Python 3.9 or later). A number after the
folder limits the runs, e.g. `run new_results 4`; an interrupted test continues with the same command.
The archived results are never overwritten.
