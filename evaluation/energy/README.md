# Energy estimate

Synaptic events and theoretical dynamic energy and power on Dynap-SE of the networks that the
[Spiking FSM builder](../../fsm_snn_app) generates for the two test cases of the paper, in both
implementations (pipelined and parallel), with the energy model of the application (Power analysis tab,
Eq. 4 of the paper, from Risi et al., 2022) and a 1 ms time step. The energy is computed from the spikes
of every neuron, so it is the same in the ideal simulator and on SpiNNaker when the spikes are the same.

## Tests

* **Idle state.** The network without input spikes, with only the initial state active: synaptic events
  per time step and power, over 500 time steps.
* **Input events.** 10 random sequences (seeds 1 to 10) of 320 input events at exactly the minimum spacing
  of each implementation (3 time steps in the pipelined one, 1 in the parallel one); each input spikes
  in an event with probability 0.5. To leave out the silent steps at the start and the end of each run,
  the values are measured over the 300 events from the 11th one, in which every time step belongs to the
  steady state:
  * mean power at the maximum input rate, idle power included;
  * synaptic events (spikes transmitted through the synapses) and energy per input event, in addition
    to those of the idle state.

  The results are the mean of the 10 sequences.
* **Simulation.** Every run is exactly what the Simulate tab of the application runs
  (`fsm_snn.pipeline.run`), with manual input spikes; each network is assumed to be implemented in a
  single core.

A network passes if the comparison of the application with the reference automaton finds no differences
and, on SpiNNaker, every neuron gives exactly the same spikes as in the ideal simulator.

## Results (3 December 2026)

All the networks pass, and the results are the same in the ideal simulator and on SpiNNaker (SpiNN-3
board, Python 3.10, sPyNNaker 7.3.0, PyNN 0.12.4):

| Network | Idle synaptic events per time step | Idle power | Synaptic events per input event | Energy per input event | Mean power at maximum input rate |
| --- | --- | --- | --- | --- | --- |
| Simple, pipelined | 3 | 9.9 µW | 13 | 65 nJ | 31 µW |
| Simple, parallel | 3 | 9.9 µW | 32 | 109 nJ | 119 µW |
| Complex, pipelined | 2 | 9.6 µW | 48 | 155 nJ | 61 µW |
| Complex, parallel | 2 | 9.6 µW | 89 | 184 nJ | 193 µW |

The power values scale with `1 / dt`, whereas the synaptic events and the energy per input event do not
depend on `dt`. These values are theoretical estimates, not hardware measurements, and they exclude the
spike sources and the static power of the platform. `results/energy.json` has, for each network and
simulator, the idle values and, for each sequence, its events, steps, spikes, power, energy and synaptic
events per input event, `reference_ok` and `differing` neurons on SpiNNaker.

## Repeat the tests

From the root folder of the repository, with the packages of the application and a SpiNNaker board
configured in `.spynnaker.cfg`:

```
.venv\Scripts\python evaluation/energy/energy.py run new_results          # about 5 minutes
.venv\Scripts\python evaluation/energy/energy.py run new_results --ideal  # a few seconds
.venv\Scripts\python evaluation/energy/energy.py summary                # results in results/
```

With `--ideal`, the test needs neither SpiNNaker nor any package (Python 3.9 or later). The archived
results are never overwritten.
