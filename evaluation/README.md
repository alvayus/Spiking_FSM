# Evaluation

Reproducible tests of the networks that the [Spiking FSM builder](../fsm_snn_app) generates, in both
implementations (pipelined and parallel). Each folder has its own script, results and README, which
explains the test and how to repeat it. The experiments with the two initial implementations are in
[`test_cases/`](../test_cases).

| Folder | Question | Test | Simulators |
| --- | --- | --- | --- |
| [`fsm_validation/`](fsm_validation) | Do the generated networks implement their FSM correctly? | 500 random FSMs in both implementations (1000 networks) | Ideal and SpiNNaker |
| [`fsm_resources/`](fsm_resources) | How many neurons and synapses do the networks need? | Calculation from the specification of the FSM, compared with the generated networks | Not needed |
| [`scaling/`](scaling) | How do the resources grow with the size of the FSM? | n-state cyclic counters and detectors of sequences of n symbols, n = 2 to 10, in both implementations (36 networks, 108 runs) | Ideal and SpiNNaker |
| [`time_step/`](time_step) | Do the networks work with other simulation time steps? | The two test cases with 64 (simple) and 9 (complex) time steps from 0.1 to 100 ms | Ideal and SpiNNaker |
| [`energy/`](energy) | How much energy would the networks consume on Dynap-SE? | Theoretical dynamic energy and power of the two test cases, idle and per input event | Ideal and SpiNNaker |
| [`pattern_detection/`](pattern_detection) | What is the detection performance of the pattern detector? | All the target patterns and near misses, and all the sequences of three input symbols | Ideal and SpiNNaker |
| [`input_perturbation/`](input_perturbation) | How does the pattern detector behave with perturbed input spikes? | The planted patterns and near misses with jitter, missing spikes and spurious spikes (44 runs) | Ideal and SpiNNaker |
| [`parameter_sensitivity/`](parameter_sensitivity) | For which neuron and synapse parameters is the Boolean behavior preserved? | Conditions deduced from the equations of sPyNNaker, checked with one parameter at a time, pairs, all at once (systematically and at random), the refractory period and random mismatch of the weights (1396 runs) | SpiNNaker, compared with the ideal simulator |

The tests of `fsm_validation/`, `pattern_detection/`, `input_perturbation/`, `scaling/`, `time_step/` and `energy/` can also be run only in the ideal simulator,
without a SpiNNaker board. Those of `parameter_sensitivity/` need a board, because the ideal simulator
does not use the neuron parameters, but the comparison of their results with the equations of sPyNNaker
does not.
