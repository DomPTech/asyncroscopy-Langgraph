# EDMORE particle diagnostics

Use an isolated EDMORE TEM twin at 127.0.0.1 port 7524. Capture moves the simulated stage and changes imaging settings. Make the AutoScript client, the EDMORE twin package and MLM3_Challenges at revision `0a7f65703fac64aecfb36278433ff95fae12a05e` importable in your notebook environment. Run from the repository root with a new output directory.

```powershell
python benchmarks/particle_capture.py outputs/paired 2
python benchmarks/particle_diagnostics.py outputs/paired/2
```

Each seed prepares the specimen once, runs the preserved reference then the current export, and records per-frame metadata, images, intermediate candidates and independent scores. Both scripts are evaluator utilities. Keep the output directory outside agent inputs. Never load these records into the workflow library. No model or API key is needed.

Open `diagnostic.md` for step-by-step results and `diagnostic.json` for the underlying metrics. Compare only paired runs within a case. Repeating a seed can produce different fields. For the fixed survey the evaluator reuses the saved scan to run the reference detector and records recovery before and after each filter. The older tiled analysis expects the node names and filters of the 54-node Claude revision. If the graph changes, verify the capture points, filters, edge handling and merge rules before comparing. The replay checks its original counts against the live score.

The TEM positioning diagnostic assumes camera and specimen axes align. STEM uses the zero-rotation assumption of this experiment. Under rotation, evaluate a calibrated transform separately. All detection metrics are centre matches. Evaluating boundary quality would require independently labelled masks.
