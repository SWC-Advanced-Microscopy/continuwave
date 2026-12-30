# ContinuWave: instructions for coding agents (and humans)

A thin diffuser in front of a camera makes a pattern that shifts locally with the tilt of the
wavefront. Comparing a test image with a reference image gives the wavefront. The original is the
MATLAB [diffuserwavefrontsensor](https://github.com/SWC-Advanced-Microscopy/diffuserwavefrontsensor).
The code is written mainly by coding agents, but it
must be readable and maintainable by people who use little or no AI. If something would confuse a
careful human reader, it is wrong.

The rules below are the basics of those of [RayCrafter](https://github.com/raycrafter-optical-design/raycrafter).


# Architecture rules

- **`continuwave.core` never imports Qt.** It holds the calculation, the cameras and the files, and can be
  used from scripts.
- **Model/view.** `continuwave.gui` displays results and turns user actions into calls on the core. It does
  no optics of its own.
- **Object-oriented, modular.** One clear responsibility per module.
- **Responsiveness first.** The GUI must respond immediately, on slow machines too. Measurements run
  in a worker thread, which always takes the newest frame and never queues them. Measure what you
  add to the path that runs for every frame.
- **File size.** Aim for files under about 1000 lines.

```
continuwave/core/   registration, integration, smooth_movement, zernike, sensor (ties them together),
                    cameras, files, psf (Strehl ratio and focal spot), focal_length, diffuser and
                    simulated_cameras (known optics), raycrafter_link, sensor_placement (the
                    simulated chip at any place and angle)
continuwave/gui/    PyQt6 + pyqtgraph application
benchmarks/         the same image pairs timed in MATLAB and in Python
tests/              test_unit (fast, no display), test_integration (GUI, headless)
```


# Code style

- Use descriptive variable names; avoid abbreviations that a newcomer would have to guess.
- Use white space well, including blank lines between functions and between logical blocks.
- Aim for lines of at most 100 characters; up to 120 is allowed where it helps readability.
- Every public module, class and function gets a docstring in the NumPy style. Keep it short for
  simple functions. Add type hints to public functions and methods.
- Where the intent of a piece of code is not obvious (physics, Qt quirks), explain it in a comment.
- Physical units go in names or comments (`_mm`, `_um`, `_px`, `_rad`).
- Once a feature is complete, remove any dead code.


# GUI conventions

- A control appearing or disappearing moves nothing else: give it its room from the start.
- All colours, fonts and the style sheet are in `gui/style.py`: warm browns, cream text and one copper
  accent, so that it does not look like RayCrafter. Do not set colours elsewhere.
- Tooltips are brief labels, a few words, never sentences of explanation.


# Tests

- A change to the calculation must keep the checks against known wavefronts passing. A new analysis
  needs at least one check against a known value.
- A bug fix comes with a test that would have caught the bug.
- A change to registration or integration is also run through `benchmarks/` (speed and accuracy).
- There may be no camera on the machine: use the simulated one, and Basler's emulated cameras
  (`PYLON_CAMEMU`, as in `test_basler.py`) for the driver code. Say that hardware is untested.


# Workflow

- Work on a branch; only Rob merges into `main`.
- Before committing: `uv run ruff check . && uv run ruff format continuwave tests benchmarks`, then the tests
  of what you changed (`uv run pytest`). Name in the commit message which tests were run.
- When a feature is done and its tests pass, ask Rob whether to commit it.
- Do small jobs yourself; delegate only large, self-contained ones.
- Stop and ask at natural check-points rather than finishing large pieces of work in one go.
- People may have changed files since you read them: re-read a file before modifying it.


# Environment

- Use `uv`. The virtual environment lives outside Dropbox. On the Mac:
  `export UV_PROJECT_ENVIRONMENT=~/uv_venvs/continuwave_mac`, then `uv sync --extra dev`.
- `uv.lock` is committed. `rm` and `mv` are aliased to interactive versions: use `rm -f` / `mv -f`.


# Decisions worth knowing

- **Tracking windows on a grid (pyramidal Lucas-Kanade) replaces `imregdemons`.** The wavefront is
  smooth, so a dense field is wasted effort. OpenCV's dense DIS flow was also tried: at its fast
  settings it was less accurate. Strong lenses stretch the pattern, so what was tracked predicts the
  rest and the stretch is undone before tracking again (`PatternTracker._refine`).
- **Mirrored gradients must change sign.** The MATLAB version mirrored them without this before its
  Fourier integration, which lost tilt and oblique astigmatism and turned some coma into tilt. Here
  the least-squares surface is found with a cosine transform instead.
- **Wavefronts follow Zemax**, as in RayCrafter: optical path difference in waves (the opposite sign of
  the phase), Zernike terms in Noll's order with an RMS of 1. Not the MATLAB version's convention.
- **Files are named `dws_...` and laid out as in MATLAB**, so that both programs can read them.
- **RayCrafter runs in a process of its own** (`raycrafter_link.watch_window`), because it takes long
  to load. ContinuWave only reads its design. The sensor exists only here: a detector in the design is
  ignored, so that the size of the chip is set in one place, and it can stand anywhere.
- **No result from a circle that is partly dark** (`registration.MOST_DARK_FRACTION`). There is no pattern
  to follow in the dark, and what was "tracked" there once turned a Strehl ratio of 0.85 into 0.
