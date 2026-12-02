# FrictionSim2D documentation

User documentation for FrictionSim2D, a package that generates LAMMPS-ready friction
simulation inputs for 2D materials, records finished runs in a local AiiDA store, and
analyses the results.

New here? Read [start/](#start) in order, then pick a guide for what you want to do.
Look things up in [reference/](#reference). Removed features are in the
[changelog](../CHANGELOG.md), not here.

## start

| Document | Covers |
|---|---|
| [installation.md](start/installation.md) | Environment setup, optional extras, verification, troubleshooting |
| [overview.md](start/overview.md) | What the package does, the simulation models, output layout, where materials and potentials are found |
| [tutorial.md](start/tutorial.md) | End-to-end walkthrough: generate every model, HPC scripts, AiiDA import, plots, amorphous blocks (melt-quench) |

## guides

How to do one job, with the reasoning behind it.

| Document | Covers |
|---|---|
| [configuration.md](guides/configuration.md) | Writing `.ini` config files, sweeps, heterostructure pairs, worked examples |
| [gui.md](guides/gui.md) | Desktop application: configure, preview in 3D, generate, build heterostructures, browse the store |
| [assistant.md](guides/assistant.md) | The GUI Assistant side pane: providers, keys, cards |
| [hpc.md](guides/hpc.md) | Scheduler scripts, two-phase submission, getting results back, `enrich-provenance` |
| [aiida.md](guides/aiida.md) | AiiDA store: graph, import, integrity verdicts and the ruling ledger, datasets, archives |
| [postprocessing.md](guides/postprocessing.md) | `postprocess read`, the stored analyses (`analyse`), writing plot documents, plot presets |
| [integrity.md](guides/integrity.md) | The post-run integrity check: rules, statuses, quarantine and rulings, thresholds |

## simulations

Simulation types that need more than a config file.

| Document | Covers |
|---|---|
| [pes_scan.md](simulations/pes_scan.md) | Static potential-energy-surface (corrugation-barrier) scans |
| [indent.md](simulations/indent.md) | Indentation runs: penetration on hold, adhesion on retract |
| [mlip.md](simulations/mlip.md) | Machine-learned potentials (DeePMD, MACE): capability matrix, models, builds, GPU jobs, verification status |

## reference

Complete, exact listings — look things up here.

| Document | Covers |
|---|---|
| [commands.md](reference/commands.md) | Every CLI command and option (`run`, `quench`, `hpc`, `aiida`, `analyse`, `postprocess`, `compare`, `fetch`, `settings`, `gui`) |
| [settings.md](reference/settings.md) | Every `settings.yaml` section and its defaults |
| [output-schema.md](reference/output-schema.md) | `output_full_<size>.json` (schema 3) and `summary_<size>.csv` |
| [plot-schema.md](reference/plot-schema.md) | Every field of every plot type |
| [python_api.md](reference/python_api.md) | Driving the package from Python instead of the CLI |
| [provenance.md](reference/provenance.md) | The provenance record (schema 2.2.0) and file tracking |

## Elsewhere

- [../CHANGELOG.md](../CHANGELOG.md) — removed features and behaviour changes that affect old results or settings
- [../tests/README.md](../tests/README.md) — test tiers, markers, layout and conventions
- [../examples/README.md](../examples/README.md) — every example config and what it shows

## Publication dataset

[`publication/`](publication/) holds the data and configuration files accompanying the
published dataset, DOI [10.82186/gs4dc-90a11](https://doi.org/10.82186/gs4dc-90a11). It
stays at this path because the dataset's instructions and tests refer to it.

- [publication/README.md](publication/README.md) — dataset overview, import instructions, and how to reproduce every publication figure
- [publication/plots_publication.json](publication/plots_publication.json) — the master plot configuration
