# Tested workflows for AI-driven electron microscopes

**What an AI agent did on a real Spectra 300, and why it should run tested workflows instead of improvising**

16 December 2026 · [asyncroscopy-Langgraph](https://github.com/whittlegears/asyncroscopy-Langgraph)

## Summary

- We built a server that gives AI agents a library of tested microscope workflows. A workflow runs the same steps each time, checks its own measurements, and stops when it cannot trust them.
- On an electron microscope simulator, four of our five challenge workflows passed every one of five seeds they were never tuned on. The fifth, finding particles, passed none. The overall score was **0.767**.
- On 16 December we let a language model control a **real ThermoFisher Spectra 300** through tool calls, without those workflows. It operated the stage, column valves, autofocus and detectors. It also read detector noise as a good result, mistook degrees for radians, and planned a stage height change that no measurement supported.
- The real instrument then showed us gaps in our own software that the simulators had hidden.

- Later that day, **four workflows from our library finished on the real Spectra**. They showed that small stage moves lose about 100 nm to backlash, which the simulators had not shown us.

The workflow scores are from a simulator. The real runs show that the workflows run and what they measured, not that every result is right.

## The problem

A language model can call microscope tools, but a tool call that succeeds is not a measurement that is right. An expert notices when an image is only noise, or when a tilt is too small to show anything. A model may not, and it reports its conclusion with the same confidence.

## What we built

The workflow server sits between the agent and the microscope.

![The workflow server](../images/workflow_server.png)

- **Workflows are graphs of steps**, run by LangGraph. A workflow without an agent step uses no language model while it runs.
- **Steps name what to do, not which vendor tool to call**, for example `optics.focus` or `stage.move`. They use metres, radians and seconds, and the server converts the units.
- **Checks are part of the workflow.** The eucentric height workflow stops if it cannot measure the height, or if its first move does not bring the specimen closer to focus.

## Results on the simulator

The challenge organisers' scorer ran our exported files on the EDMORE digital twin, on seeds 3301–3305.

| Task | Passed | Mean time |
|---|---|---|
| TEM autofocus | 5 of 5 | 10.7 s |
| Eucentric height | 5 of 5 | 8.8 s |
| Centre the C2 aperture | 5 of 5 | 19.1 s |
| Count particles over a raster | 5 of 5 | 13.0 s |
| Find particles | **0 of 5** | – |
| **Overall score** | **0.767** | |

Particle finding detects the particles, but reports them in the wrong place: the simulator's starting stage move leaves an offset of 300–550 nm that the workflow does not know about.

## A session on the real Spectra 300

The agent was asked to try eucentric height. It had direct access to the microscope's tools. This is taken from the app's log of its tool calls (local time).

| Time | What the agent did | What was really happening |
|---|---|---|
| 16:08–16:09 | Took two camera images, tilted the stage between them, and said the sample was "close to the eucentric height" | The second image holds **0.86 counts per pixel** on average: detector noise, with no specimen in it |
| 16:10 | Ran autofocus, which failed | The column valves were closed, so there was no beam |
| 16:10 | Opened the column valves and ran autofocus again | Autofocus reported no error, but later images were still blurred |
| 16:14 | Announced a tilt "to 0.075 rad" | The image metadata records 0.00131 rad, which is **0.075 degrees**: 57 times less than it believed |
| 16:14 | Saw a different image, and planned to raise the stage by 10 µm as a trial | Nothing it had measured gave that distance or direction |
| 16:15 | Was told not to change the height, and to return the stage | The height stayed where it was |
| 16:23 | Searched the library, and told the user there were no workflows | Our server had a fault, described below, and served none |
| 16:24 | Tilted again, saw a shift, and asked to change the height | We measured 21 nm in one direction. The same tilt change at 16:14 gave 16 nm in another. A height error moves the image along one line, so these shifts cannot show which way to move |

| Camera image the agent judged | HAADF image after autofocus |
|---|---|
| ![Detector noise](camera_noise.png) | ![Blurred HAADF image](haadf_after_autofocus.png) |
| No beam, only detector noise. | Field of view 66 nm, 512 × 512 pixels. Real signal, but no sharp detail. |

Each tool worked. The errors were in what the agent took the results to mean.

## Our workflows on the real Spectra 300

We ran these from the command line or through the workflow server, without a language model, at 512 × 512 pixels.

| Workflow | Result on the Spectra |
|---|---|
| `calibrate_stage` | Finished 4 of 5 runs. One stopped with "Another scantask is already active", because something else was scanning |
| `map_region` | Finished both runs. Each mapped 3 × 3 µm in 4 tiles and 20 s, and neighbouring tiles matched with a quality of 0.96 or more |
| `raster_count` | Finished, but **its count of 145 is wrong**: the area is a film with holes, and it counted the film's texture as particles |
| `find_particles` | Finished and reported 1 particle, which nobody has checked |
| `tilt_pair`, a new draft | Saved through the server's drafting tool and finished: the image moved 361 nm for a tilt of 1.94° |

![Four scans from map_region](spectra_map_tiles.png)

*The four scans that `map_region` took, each 2 µm wide, shown side by side and not stitched.*

**Backlash.** `calibrate_stage` gave a scale of 0.70 and 0.74 with moves of 0.4 µm, and 0.87 and 0.80 with moves of 1.2 µm. A real scale does not depend on the distance, so the stage loses part of each move. Larger moves help, but two equal runs still differ by 8%.

**Height error.** We tilted the stage to −2°, 0° and +2° twice, with the height fixed, using a script and not a library workflow. The image position at 0° depended on the direction of the last tilt, by about 200 nm. Comparing only tilts reached from the same side, repeats agreed to about 10 nm and gave a height error of **about 5 µm**. The agent's tilt of 0.05° was far too small to show this. The single pair from `tilt_pair` would give 11 µm, about twice as much, so one pair is not enough either. We did not change the height, so which way to move is not known.

## What the real microscope taught us

We compared what the Spectra offers with what the workflows need.

| Finding | Effect |
|---|---|
| A workflow library made before we added proofs of testing served no workflows at all | The agent was told there were none, and improvised. **Fixed and tested** |
| The microscope's autofocus ran only AutoScript's fine C1/A1 correction, and did not report its quality | It said "completed" on a blurred image. **Fixed in the source, not yet installed on the microscope** |
| The tool that moves the stage does not say that it uses degrees | The agent assumed radians |
| The server has no tool to set the scan size, and does not report it | Our adapter offered no scanning, so no imaging workflow could start. **Fixed, and used in the runs above** |
| The server has no tool to set the camera's size and exposure | The TEM workflows cannot run there |
| The beam blanker is reported under a different name than on the simulator | Our adapter could not tell whether the beam was blanked. **Fixed** |
| Spectra are saved without the energy scale under the name we read | Our adapter would reject a spectrum after acquiring it (found by reading the code, not by a test) |

Reading also worked where it mattered: the adapter read focus, field of view, image shift and stage position with the right units, and fetched the raw counts of saved images from the instrument's data server.

## Limits

- All workflow scores are from a simulator. On the Spectra, only scanning workflows have run, on one specimen.
- The real session was one agent, one model and one short attempt. It shows what can go wrong, not how often.
- Our eucentric height workflow needs tools that the Spectra's server does not have yet, so we could not compare it with the agent on the same task.
- The model cannot yet write these workflows by itself. The latest saved attempts in our notebooks failed every task.

## Next steps

1. State the units of every stage tool in asyncroscopy, and add tools for the scan size and the camera's size and exposure.
2. Make `calibrate_stage` use larger moves, and make `raster_count` refuse a film that has no separate particles.
3. Repeat the eucentric height task both ways, freehand and as a workflow, and compare them.
4. Require a person's approval for stage moves and valve changes whenever an agent works freehand.
