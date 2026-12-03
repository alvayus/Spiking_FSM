# Detection performance of the pattern detector

Detection performance of the networks that the [Spiking FSM builder](../../fsm_snn_app) generates for the
complex case of the paper, in both implementations (pipelined and parallel), in the ideal simulator
and on SpiNNaker.

An input event is a time step in which at least one input spikes, and the inputs that spike in it are
its input symbol. The target pattern consists of three consecutive input events:

1. The first one includes A.
2. The second one includes C or D, but not B.
3. The third one includes both B and C.

## Tests

| Test | Input events | Content |
| --- | --- | --- |
| `planted` | 3871 | The 192 possible target patterns and the 776 possible near-miss distractors, each exactly once, in random order (seed 7) and separated from each other |
| `sequences` | 3377 | The 3375 possible sequences of three input symbols, each exactly once and overlapping (De Bruijn sequence): 192 target patterns and 3183 sequences that are not |

Nothing is sampled: both tests cover all the possible combinations, so their sizes come from the pattern.

* **Input symbols.** At least one of the four inputs spikes in each event, so there are 2⁴ − 1 = 15 input
  symbols. Each detection depends only on the last three symbols, so there are 15³ = 3375 sequences.
* **Target patterns.** 8 symbols include A (first event), 6 include C or D but not B (second event) and
  4 include both B and C (third event): 8 · 6 · 4 = 192 target patterns.
* **Near-miss distractors.** They are the sequences that break exactly one of the five conditions of the
  pattern and meet the other four:

  | Broken condition | Symbols of each event | Distractors |
  | --- | --- | --- |
  | No A in the first event | 7 · 6 · 4 | 168 |
  | B in the second event | 8 · 6 · 4 | 192 |
  | No C or D in the second event | 8 · 1 · 4 | 32 |
  | No B in the third event | 8 · 6 · 4 | 192 |
  | No C in the third event | 8 · 6 · 4 | 192 |
  | Total | | 776 |

  With no C, D or B in the second event, only A can spike in it, so there is only one symbol. The other
  3375 − 192 − 776 = 2407 sequences break two or more conditions, and they are only in `sequences`.
* **Input events.** In `planted`, an event with only B separates each sequence from the next one. B alone
  cannot be part of a target pattern, so no other pattern can be formed between them. Therefore,
  968 sequences of 3 events and 967 separators are 3871 events. In `sequences`, each event from the
  third one on completes a different sequence, so there are 3375 + 2 = 3377 events. They overlap, so
  the target patterns also overlap.
* **Simulation.** Both tests run exactly what the Simulate tab of the application runs
  (`fsm_snn.pipeline.run`), with the design `pattern_detector.json`, manual input spikes and a 1 ms
  time step. The input events are at exactly the minimum spacing: 3 time steps (pipelined) or 1
  (parallel). Each network runs alone on SpiNNaker, with the parameters of Table 1 of the paper.
* **Detection.** The network detects a pattern when an AND gate of the transition to the state Detected
  spikes, 4 time steps after the last event of the pattern. The latch of Detected is not used because,
  in the parallel implementation, the next event can leave this state before its latch is set. Any
  other spike of these gates is a false positive.

A test passes if:

* All the target patterns are detected and there are no other detections.
* The target patterns given by the conditions are the same as those given by the reference automaton
  ([`reference.py`](../../fsm_snn_app/fsm_snn/reference.py)).
* The comparison of the application with the reference automaton finds no differences: active states
  after each event, final state and expected spikes of each state.
* On SpiNNaker, every neuron gives exactly the same spikes as in the ideal simulator.

## Results (1 December 2026)

All the tests pass. The results are the same in both implementations, in the ideal simulator and on
SpiNNaker (SpiNN-3 board, Python 3.10, sPyNNaker 7.3.0, PyNN 0.12.4):

| Test | Target patterns | True positives | False positives | False negatives | Other sequences rejected |
| --- | --- | --- | --- | --- | --- |
| `planted` | 192 | 192 | 0 | 0 | 776 of 776 |
| `sequences` | 192 | 192 | 0 | 0 | 3183 of 3183 |

| File | Content |
| --- | --- |
| `pattern_detection.py` | Script that generates the tests, runs and checks them, and shows their results |
| `results/results.json` | Result of each test, implementation and simulator. `sequences`: sequences evaluated; `rejected`: those that are not target patterns and were not detected; `reference_ok` and `app_ok`: the second and third conditions above; `differing`: neurons whose spikes differ between SpiNNaker and the ideal simulator; `spikes`: total number of spikes |
| `results/planted.csv` | The 968 sequences of the first test, in order: type (`target`, or the condition that the distractor breaks), their three input symbols and whether each network detected them (1) or not (0) in each simulator |

## Repeat the tests

`pattern_detection.py` repeats both tests automatically and ends with a summary, for example
`RESULT: all 8 tests pass`. Download the whole repository, because the script uses the application in
`fsm_snn_app/`, and open a terminal in its root folder.

### Only in the ideal simulator

It needs Python 3.9 or later, but no SpiNNaker board and no packages. It takes about one second:

```
cd evaluation/pattern_detection
python pattern_detection.py run new/ideal --ideal
```

### In the ideal simulator and on SpiNNaker

It needs a SpiNNaker board, configured in `.spynnaker.cfg` as usual for sPyNNaker, and the packages
of the application. It takes less than one minute on a SpiNN-3 board. On Windows:

```
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -r fsm_snn_app/requirements-optional.txt
cd evaluation/pattern_detection
..\..\.venv\Scripts\python pattern_detection.py run new/spinnaker
```

Before starting, the script checks that PyNN is available and that the board answers.

### Other commands and options

```
python pattern_detection.py summary                           # results in results/
python pattern_detection.py summary new/ideal                 # results of your test
python pattern_detection.py run new/seed1 --ideal --seed 1    # another order of the first test
python pattern_detection.py inputs planted parallel           # spike times (ms) of each input
```

* To repeat a test in the web application, open the design `pattern_detector.json` and choose the
  implementation. In the Simulate tab, choose a 1 ms time step and the *Manual* mode, and paste the
  spike times printed by `inputs`. The application compares the simulation with the reference
  automaton, while the true and false positives are counted by the script.
* Existing results are never overwritten.
* Exit code: 0 if all the tests pass, 1 if any fails (or if a simulation stops with an error) and 2 if
  it cannot start.

### How the script was checked

* With five other orders (seeds 1 to 5), all the tests also pass in the ideal simulator.
* The checks detect errors: we removed each synapse of both networks, one at a time, in the ideal
  simulator (356 modified networks). `planted` fails in 126 of them, with false positives or
  negatives in 87, and `sequences` fails in 131, with false positives or negatives in 88. In the
  other networks, the change did not affect the signals that are compared.
