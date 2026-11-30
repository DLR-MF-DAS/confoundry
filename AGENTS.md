# Working on Confoundry

## Scope and architecture

Confoundry is an Earth-observation and causal-analysis library, not just the
Norwegian Ocean project. Changes to its architecture must cover downloading,
raster ingestion, causal discovery, residualization, graph analysis, effects and
interventions, prediction, validation, stratification, and scientific reports.
The ocean workflows are one domain of this library.

Reusable implementations belong under `src/confoundry/` in domain packages.
Public Python functions must accept explicit dataframes, paths, or keyword
arguments and return documented results. Keep argument parsing and command-line
error presentation in CLI adapters. Do not call a CLI callback or spawn another
Confoundry command to compose library workflows. Keep `scripts/*.py` and legacy
`python -m confoundry.<module>` entry points as compatibility adapters.

The canonical packages are `data`, `downloaders`, `causal`, `graphs`,
`prediction`, `stratification`, `validation`, `ocean`, and `reports`. All CLI
parsing belongs in `_cli/`; `commands.py` is a compatibility import for the
ocean/staged-holdout adapters. `_registry.py` maps the 34 migrated module
commands to canonical functions and unified CLI paths. Forty former top-level
implementation modules are now thin forwarding modules. Add new functionality
to the domain packages, not to those forwarding modules.

`_compat.py` preserves legacy imports and forwards patched globals to the
canonical implementations. Keep its private attribute names distinct from
real implementation helpers (notably the remote module's `_command`).
Namespace forwarding includes `__dict__`: pytest 9.2 and other patching tools
restore attributes from dictionary snapshots. Keep reads, writes, deletion,
and dictionary inspection pointed at the same canonical module namespace.
Python APIs raise standard exceptions; CLI adapters format them as Click errors.
Library plotting defaults to no automatic display, while compatibility commands
retain the original interactive defaults.

Use the canonical domain imports inside the library. Preserve old imports where
practical, including saved-model references and established module commands.
Keep `import confoundry` lightweight: no data reads, downloads, argument parsing,
root logging configuration, or eager imports of optional training dependencies.

## Findings from the repository audit

- The first library refactor covered the ocean scripts but left most drought
  workflows in top-level modules with large Click command bodies. A public
  facade alone does not complete the repository-wide refactor.
- Catalogue databases describe source rasters; analysis-ready databases contain
  measurements. Do not present catalogue metadata as observed pixel values.
- Raster row/column values are original grid indices. Preserve the reference
  grid, coordinate system, nodata handling, scaling, and temporal alignment.
- DirectLiNGAM, VAR-LiNGAM, FCI, graph grouping, graph clustering, and DoWhy effect
  estimation are distinct operations. Preserve their assumptions and defaults.
- VAR-LiNGAM requires consecutive monthly series; do not concatenate spatial
  windows into artificial temporal transitions. Matrix orientation, lag order,
  bootstrap intervals, and stability checks have regression coverage.
- Residualization fitted for a holdout experiment must use the training period.
  Contemporaneous association and future prediction are different questions.
- Land-cover, aridity, and irrigation workflows rely on the original pixel
  footprints, independent covariates, quality-control populations, and spatial
  block uncertainty. Higher aridity-index P/ET0 values mean wetter conditions.
- Ocean preprocessing averages CMEMS depths of 10 m or less, sums plankton
  groups per observation, and excludes zero/nonfinite total abundance. Keep
  seasonal sine/cosine predictors and established feature-selection behavior.
- Some workflows deliberately replace named DuckDB tables; others require a
  new output directory. Document each contract and preserve existing safeguards.
- `confoundry.downloaders` contains provider adapters; the configured production
  download workflow uses FetchEO. Do not silently substitute one for the other.
  The historical `downloaders/gmia.py` and `esa_worldcover.py` files contain no
  active provider classes. Working ancillary-raster utilities are in
  `data.covariates` and `data.landcover`; do not advertise the placeholders as
  implemented downloader providers.

## Data and user artifacts

Data and generated scientific reports are local artifacts, not package assets
or GitHub Pages content. Do not commit databases, models, rasters, credentials,
caches, or generated reports. Keep packaged HTML templates with their package.

The Norwegian Ocean working database is normally
`data/norwegian_ocean/norwegian_ocean_monthly_simplified.duckdb`. Original raster
files and the source catalogue were on Terrabyte; do not assume they are locally
available or that an SSH session is active. Tests must use temporary fixtures.

The audit found untracked literature `.tex` and `.bib` drafts in `docs/`.
Preserve unrelated user files and do not include them in refactor commits or
documentation builds. Review `git status` before staging explicit paths.

## Verification and documentation

Use `uv sync` and the installed package rather than inserting `src` into
`sys.path`. Optional KAN training requires `uv sync --extra kan`.

Run the relevant regression tests, then the full suite for architectural changes:

```sh
uv run pytest -q
uv build
uv run python -W error::UserWarning -m confoundry.documentation --output site
```

Test Python APIs directly as well as CLI compatibility. Include a working
directory outside the repository and unrelated process arguments when checking
library independence. Use small synthetic databases/rasters for end-to-end
checks. Compare numerical behavior when moving scientific code.

`test/test_library_workflows.py` checks all migrated CLI routes, explicit Python
signatures, lightweight domain imports, the dependency boundary, a complete
drought residualization/discovery/diagnostics/reporting/grouping workflow, and
catalogue-to-raster-measurement ingestion. Existing scientific tests continue to
exercise legacy imports. All-null columns can acquire nullable integer dtypes
when round-tripped through DuckDB; compare values and missingness appropriately.

Documentation is built by `confoundry.documentation` from an explicit API and
guide allowlist, plus `docs/site/`. GitHub Actions publishes it to
https://dlr-mf-das.github.io/confoundry/. Cover every domain in the API reference,
provide Python examples for drought as well as ocean workflows, and keep the
command migration map current. Verify the built site and deployed workflow when
publication is part of the task. This publishes documentation, not a PyPI release.
