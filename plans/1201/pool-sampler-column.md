---
date: 2026-12-07
authors:
  - eshwarprasadS
issue: https://github.com/NVIDIA-NeMo/DataDesigner/issues/1201
status: proposal
---

# Plan: `pool-sampler` column for per-record sampling from a list or weighted dict

## Summary

Add a built-in column type, `pool-sampler`, that draws values from a pool held in another column of
the same record. A pool is a list (drawn uniformly) or a dict of value to weight (drawn by weight),
and it can come from the seed dataset or from an earlier column.

The column is a cell-by-cell generator. A row whose pool is invalid fails on its own, and the
scheduler's existing per-row failure handling drops that row and keeps the rest.

Seeding is optional. A seeded draw is keyed on the row's absolute index, which needs one engine
change: cell generators don't receive their row index today, so the scheduler would expose it
through a context variable, next to the row-group start offset it already sets.

Delivery is one implementation PR after this plan, optionally preceded by the row-index change.

Code citations are DataDesigner `main` @ `861a0828` (2026-12-03). Paths are relative to
`packages/data-designer-<pkg>/src/data_designer/` unless they start with `packages/`, `fern/`,
`architecture/` or `plans/`. "Observed" marks results of small no-LLM runs (probes) against
data-designer 1.0.1 (pandas 3.1.1) and 1.1.0 (pandas 3.1.2), both with pyarrow 24.0.0, unless a
single version is named. "The prototype" is an unpublished full-column plugin implementation of this
proposal that some probes used.

## Problem

Some pipelines keep a sampling pool in each record, and each output row draws from its own record's
pool. The pool differs between records and may be a list or a weighted dict. DataDesigner has no
built-in, config-only way to express this. The motivating workloads are described in #1201.

- **Sampler columns can't read other columns.**
  - `SamplerColumnConfig.required_columns` returns `[]` (`config/column_configs.py:92-94`).
  - `SamplerColumnGenerator` is a `FromScratchColumnGenerator` that uses only `len(data)`
    (`engine/column_generators/generators/samplers.py:29-38`). The sampler engine starts from
    `DataFrame(index=range(num_samples))` (`engine/sampling_gen/generator.py:118`).
  - A condition column becomes a sampler-DAG node (`engine/sampling_gen/schema.py:65-70`), and a
    node that isn't a sampler raises `Column '<name>' not found in schema` (`:139`). #614 rejects
    non-sampler subcategory parents at config validation (`config/data_designer_config.py:50-64`).
- **Expression columns can't express it.**
  - Jinja's `random` filter (allowed at `engine/processing/ginja/environment.py:54`) picks one
    element with Python's global `random` module. It has no weights, no sampling without
    replacement and no seed.
  - The output is text, cast at most to `int`, `float` or `bool`
    (`engine/column_generators/generators/expression.py:28`).
  - Observed: a dict pool from a DataFrame seed renders as a `(key, weight)` pair, and an empty or
    null pool drops the row (`expression.py:70-97`).
- **Custom columns can't be part of a YAML or JSON config.** `generator_function` serializes as the
  function's `__name__` (`config/column_configs.py:735-737`), and loading needs a callable decorated
  with `@custom_column_generator` (`:700-706`). `data-designer create` also accepts a Python module
  that defines `load_config_builder()`
  (`packages/data-designer/src/data_designer/cli/commands/create.py:17-20`), but the pipeline is
  then code rather than a config file.

## Goals

1. Per-record sampling from list and weighted-dict pools, expressible in a config file and run with
   `data-designer create`.
2. An empty or null pool keeps the row; an invalid pool drops only its row.
3. Optional seeding whose draws don't depend on row-group scheduling, `buffer_size`, skipped rows or
   resume, and that agree between preview and create, with ordered seed sampling (the default,
   `config/seed.py:115`).
4. Works with `skip.when`, `propagate_skip`, preview and resume, like other single-column types.

## Non-goals

- **Sampling from other rows**, such as few-shot examples drawn across records. It needs rows
  beyond the current record, which is a different problem; it would be a separate proposal.
- **A run-level seed for all samplers.** `RunConfig` has none, and samplers draw from numpy's global
  `RandomState` (`engine/sampling_gen/utils.py:39-40`, `engine/sampling_gen/generator.py:66`).
- **Changes to the existing `sampler` column.**
- **Row growth or fan-out.**
- **Distribution statistics for the column.** It reports the general column statistics (Design,
  "Profiling and introspection").

## User-facing API

```yaml
columns:
  - name: region
    column_type: pool-sampler
    source_column: geography_pool   # list -> uniform, dict -> weighted
    num_samples: 1
    return_scalar: true

  - name: sampled_tools
    column_type: pool-sampler
    source_column: tool_list
    num_samples: 2                  # without replacement by default
    storage_encoding: json          # recommended for nested or mixed-type values (Design, "Storage")
```

```python
dd.PoolSamplerColumnConfig(name="region", source_column="geography_pool", num_samples=1, return_scalar=True)
```

| Field | Default | Notes |
|---|---|---|
| `source_column` | required | column holding each record's pool |
| `num_samples` | 1 | at least 1 |
| `replace` | `false` | without replacement, draws `min(num_samples, pool size)` |
| `return_scalar` | `false` | returns the value instead of a one-element list; only with `num_samples: 1` |
| `seed` | unset | optional int, at least 0 |

`storage_encoding` is the existing field every column inherits (`config/base.py:111-114`).

## Semantics

| Pool value | Result |
|---|---|
| list, tuple or numpy array | uniform draw |
| set | sorted when its values can be compared, otherwise kept in iteration order; then drawn uniformly |
| dict of value to weight | drawn by weight; keys with weight 0 are dropped; keys with weight `None` count as absent, because file seeds pad keys missing from a record with `None` (Pool normalization) |
| text starting with `[` or `{`, within a size limit | parsed as JSON, then as a Python literal (nothing is executed), then handled as above. A column that mixes lists and dicts reaches generators only as text (Pool normalization) |
| empty list or dict, null cell (`None`, `NaN` or `pd.NA`), or dict with no positive weight | `None` with `return_scalar`, `[]` otherwise; the row is kept |
| negative, infinite, `NaN` or non-numeric weight; text over the limit or not parseable; any other value | invalid; the row is dropped (Design, "Errors") |

- The column draws positions. Without replacement it draws `min(num_samples, pool size)` of them, so
  a list with duplicate values can still return the same value twice.
- The output is the list of drawn values in draw order, or the single value with `return_scalar`,
  as Python built-ins (Design, "Storage").
- A set's iteration order can depend on hash randomization, so seeded draws from a set whose values
  can't be compared may differ between processes.

## Design

### Config

`PoolSamplerColumnConfig(SingleColumnConfig)` in `config/column_configs.py`:

- `column_type: Literal["pool-sampler"]`, plus the fields in the table above.
- Validators:
  - `return_scalar` requires `num_samples == 1`;
  - `source_column` must differ from `name`;
  - with list output (`return_scalar: false`), `skip.value` must be `None`. `skip.value` can only be
    a scalar (`config/base.py:50-53`), and a scalar next to lists can't be stored in one column.
    Expression columns coerce `skip.value` to their dtype for the same reason
    (`config/column_configs.py:457-471`). With `return_scalar`, `skip.value` should have the type
    of the drawn values.
- `required_columns` returns `[source_column]` and `side_effect_columns` returns `[]`
  (`config/base.py:138-159`).
- `skip.when` (#479) is allowed. Only `sampler` and `seed-dataset` columns reject `skip`
  (`config/base.py:116-124`).
- **Registration:**
  - the `ColumnConfigT` union (`config/column_types.py:32-44`). `DataDesignerColumnType` is
    generated from the union (`:47`), so the enum member follows;
  - the display order (`:82-98`), which `display_sample_record` walks
    (`config/utils/visualization.py:330-333`), and the type-to-class map (`:143-155`);
  - the exports in `config/__init__.py:16-30` and `:142-160`;
  - a statistics class (Design, "Profiling and introspection").

### Engine: a cell-by-cell generator

- `PoolSamplerCellGenerator(ColumnGeneratorCellByCell[PoolSamplerColumnConfig])` goes in a new
  `engine/column_generators/generators/pool_sampler.py`. The base class is documented for "a
  per-row transform" (`engine/column_generators/generators/base.py:320-345`).
- `generate(data: dict) -> dict` normalizes `data[source_column]`, draws positions, and writes
  `data[name]`. Drawing positions keeps each value's own type; drawing values directly would convert
  a mixed pool to one numpy dtype (`np.random.Generator.choice([1, "a"])` returns a numpy string).
- Register it in `engine/column_generators/registry.py:45-57` and add it to the DAG column types in
  `engine/column_generators/utils/generator_classification.py:17-27`.
- The scheduler gives each cell task a copy of its row (`_run_cell`, `async_scheduler.py:2343-2385`).
  The default `agenerate` runs `generate` in a worker thread (`base.py:135-143`).
- numpy is imported through `data_designer.lazy_heavy_imports`, per AGENTS.md ("Fast imports").

### Errors

`generate` raises `PoolSamplerError` for an invalid pool: a new `DataDesignerError` subclass in
`engine/column_generators/utils/errors.py`, next to the other generator errors (`:9-18`). Its message
names the column, the reason and a truncated repr of the pool. The scheduler treats
`DataDesignerError` as an expected non-retryable error (`async_scheduler.py:2702-2711`): it logs a
warning and, for a cell task, drops only that row (`:2079-2104`). Observed (data-designer 1.0.1): a
cell-by-cell custom column that raised on one of 6 rows, with `buffer_size=2`, dropped only that row
and returned 5; the prototype, raising on the same row, dropped its whole row group and returned 4.

Each invalid pool counts as a non-retryable failure toward early shutdown, in a window of the last 10
task outcomes across all columns, successes included (`:317`, `:1803-1812`, `:2021`, `:2052-2053`).
Expression columns' row drops don't count, because they happen inside a successful batch task
(`:2450-2480`). If the failure share reaches the threshold (0.5 by default,
`config/run_config.py:48-66`), the run stops, keeps the row groups completed so far and returns a
partial dataset; it raises only when no records were produced (`async_scheduler.py:1380-1390`;
`packages/data-designer/src/data_designer/interface/data_designer.py:322`). Slurm runs turn early
shutdown off by default (`slurm/planning/resolution.py:63-72`). Open questions 7 and 8.

The per-row warning comes from the scheduler (`async_scheduler.py:2085-2090`); one aggregated count
per reason would need a scheduler change (open question 9).

### Row index for cell generators (engine change)

For every task, the scheduler sets `current_row_group` and `current_row_group_start_offset`
(`async_scheduler.py:1943-1968`; `engine/context.py:8-11`, `:24-26`). A cell task's slot within its
row group is `Task.row_index` (`engine/dataset_builders/scheduling/task_model.py:20-25`), but
`ColumnGeneratorCellByCell.generate` receives only the row dict (`base.py:320-345`), so a cell
generator can't tell which row it is generating.

The plan adds a context variable for the row index to `engine/context.py`. `_execute_task_inner`
sets it from `task.row_index` with the other context variables and resets it in the same `finally`;
it is `None` for batch and from-scratch tasks. One accessor returns the absolute index,
`current_row_group_start_offset` plus the row index, or `None` when either is unset. It starts as an
internal engine API (open question 6). Context variables reach the worker thread that runs a
synchronous `generate` (`engine/context.py:13-16`).

Context variables are how the scheduler already passes per-task state: the row-group offset and the
`RuntimeCorrelation` record (`engine/observability.py:22-30`, set at `async_scheduler.py:1951-1961`).
The alternatives are a new argument to `generate`, which changes the signature of every cell
generator, plugins included; a reserved key in the row dict, as rows already carry for skip metadata
(`engine/dataset_builders/utils/skip_tracker.py:15`), which every cell generator, custom columns
included, would then receive; and the batch DataFrame index, which only batch generators get
(`engine/dataset_builders/utils/row_group_buffer.py:71-85`).

The absolute index is the row's planned position in the run. For the original row groups the start
offset is `row_group * buffer_size`; row groups added when a resume raises `num_records` continue
from the original target (`engine/dataset_builders/row_group_plan.py:204-209`). On resume the offset
counts the row groups skipped (`engine/context.py:24-26`), and skipped or dropped rows don't shift
other rows' indices. Preview runs through the same scheduler as a single row group from offset 0
(`engine/dataset_builders/dataset_builder.py:613`). `SeedDatasetColumnGenerator` already reads the
start offset for ordered seed sampling (`engine/column_generators/generators/seed_dataset.py:46-49`).

### Randomness and seeding

- **`seed` set:** each row draws from
  `np.random.default_rng([seed, zlib.crc32(name.encode()), absolute_row_index])`. The column key
  keeps two columns with the same seed from drawing correlated values. If `seed` is set and the
  absolute index is unavailable, the generator raises rather than guess.
- **`seed` unset:** each row draws from a fresh `np.random.default_rng()`, so no generator is shared
  across worker threads. Unseeded draws don't follow `np.random.seed`, unlike sampler columns
  (`architecture/sampling.md:72`): with draws spread over worker threads, a shared global stream
  would assign values to rows in scheduling order anyway. `seed` is the way to get repeatable draws.
- Observed with the prototype, which keyed draws on the row-group start offset plus the batch
  DataFrame index: seeded draws were identical across `buffer_size` values, and seeded preview
  matched create. The cell-by-cell version must show both again (Test plan).
- A weighted draw maps a position to a key, so rewriting the same pools in another key order changes
  seeded draws.

### Pool normalization

What a generator receives (observed). Cell-by-cell and full-column generators receive the same
values.

| Seed source | List pool | Dict pool |
|---|---|---|
| `DataFrameSeedSource` | `numpy.ndarray` | list of `(key, weight)` tuples |
| parquet or JSONL `LocalFileSeedSource` | `numpy.ndarray` | dict with every key seen in any row; keys absent from the row are `None` |
| a column mixing lists and dicts | parquet: can't be written; JSONL: JSON strings; DataFrame: Python repr strings | same |

Under the rules above, the DataFrame form of a dict would be drawn uniformly as pairs (open
question 4).

### Storage

The column returns Python built-ins: numpy scalars are converted, and tuples and arrays become lists.
DataDesigner's JSON storage codec accepts only those types (`config/utils/storage_encoding.py:272-285`).

Create writes each row group to Parquet, and a column needs one Arrow type. Values of different types
in different rows (`1` and `"two"`), or lists next to scalars, can't be stored natively; dicts with
different keys are stored as one struct, with missing fields as nulls (observed with pyarrow 24.0.0).
A failed write raises `ArtifactStorageError` (`engine/storage/artifact_storage.py:317-352`), which
checkpointing logs at ERROR without writing that row group, and the run continues
(`async_scheduler.py:1656-1660`). Preview writes nothing to disk (`dataset_builder.py:613-614`), so it
doesn't surface the problem. This row-group loss applies to every column type; the plan doesn't
change it.

The plan keeps native Parquet as the default and JSON storage opt-in through `storage_encoding: json`
(#1045), as for other column types. `validate_parquet_storage` (`engine/validation.py:92-150`), which
checks only LLM-structured schemas today, gains a warning for `pool-sampler` columns without
`storage_encoding: json`. It is a warning rather than an error, because a pool's contents depend on
the data. The docs say when to set it. Open question 3.

### Validation

No existing check covers `source_column` (`engine/validation.py:65-89`): a misspelled one passes
`data-designer validate` and fails when the run starts
(`engine/dataset_builders/utils/execution_graph.py:98-103`). The plan adds a check that it names a
known column, reported as `ViolationType.INVALID_REFERENCE` (`engine/validation.py:42`), next to the
storage warning above.

### Profiling and introspection

- **Profiling:** add `PoolSamplerColumnStatistics(GeneralColumnStatistics)`, with
  `column_type: Literal["pool-sampler"]`, to `ColumnStatisticsT` and `DEFAULT_COLUMN_STATISTICS_MAP`
  (`config/analysis/column_statistics.py:392-414`). Without it the column's statistics carry
  `column_type="general"` (`:79`), and the report includes only display-order types
  (`config/analysis/utils/reporting.py:49-52`, `:103-104`), so the column would be left out of
  `to_report()`. Custom, embedding and image columns fall back the same way today; plugins get a
  generated class (`config/analysis/column_statistics.py:416-429`).
- **Agent introspection:** `data-designer agent types columns` lists the types in `ColumnConfigT` and
  shows the first paragraph of each config class's docstring (`architecture/agent-introspection.md`).
  That paragraph should describe the column well enough for an agent to choose it. Observed
  (data-designer 1.0.1): the prototype's config class was listed with its docstring line.

### Slurm

Slurm keeps its own list of built-in column types, `builtin_columns`
(`slurm/services/wiring.py:1003-1015`), and treats any other type as unrecognized (`:1016-1024`). The
implementation PR adds `pool-sampler` there.

Multi-shard runs accept only the types in `_SHARDABLE_COLUMN_TYPES`
(`slurm/planning/resolution.py:50-62`; #1113 covers plugin and custom types), and
`_validate_sharding_constraints` (`:326-367`) holds the other multi-shard rules. Supporting
`pool-sampler` there means adding it to the allowlist, since unseeded draws depend only on their own
row, and requiring `storage_encoding: json` for it in multi-shard runs. Shard outputs must have
identical schemas to be merged (`slurm/state/collection_schema.py:44-56`), and natively stored values
whose types depend on the data could differ between shards and fail the merge after every shard has
run.

Seeded draws need handling. Each shard has a global record range (`slurm/contracts.py:292-293`,
`slurm/planning/models.py:399-409`), but it runs a local `create(num_records=shard.requested_records)`
(`slurm/client/execution.py:583-597`) over its own block of the seed dataset (`PartitionBlock`,
`:485-494`). Local indices restart at 0, so every shard would reuse the same random streams. Options
(open question 10):

- (a) reject seeded `pool-sampler` columns in multi-shard runs;
- (b) derive a per-shard RNG seed, the column's `seed` mixed with the shard index. The Slurm client
  already modifies each shard's builder: it rewrites the seed-dataset source and selection
  (`slurm/client/execution.py:485-494`). Streams then differ across shards and are reproducible for
  the same shard plan, with no engine change;
- (c) pass each shard's start index into the engine as a global row offset. It has to be separate
  from the row-group start offset, which also positions ordered seed reading
  (`engine/column_generators/generators/seed_dataset.py:46-49`), so it is more plumbing than (b) for
  the same guarantee.

This plan proposes (b), with (a) as the minimum. No option makes a seeded multi-shard run match a
single-node run: shards split the seed dataset by its size (`PartitionBlock.to_index_range`,
`config/seed.py:45-54`), while record ranges split `num_records` (`slurm/planning/compiler.py:231-237`),
so an output row can come from a different seed row than on one node. This holds for every column
that reads seed data.

### Performance

The column runs one scheduler task per row, plus a worker-thread hop with the default `agenerate`,
and each row builds a numpy generator: a `SeedSequence` from the key when seeded, OS entropy when
not. DataDesigner's docs recommend full-column generation for vectorized work that doesn't call an
LLM (`fern/versions/latest/pages/concepts/custom_columns.mdx:79`); this column is per-row by nature,
and cell-by-cell is what gives it per-row failure handling. The implementation PR benchmarks 10^5 and
10^6 rows, seeded and unseeded, with the threaded and an inline `agenerate`, against the full-column
prototype, including a workload with several `pool-sampler` columns per record. If the thread hop
dominates, `agenerate` can call `generate` inline, which is safe for a short CPU-only call (open
question 11). None of this has been measured yet.

## Alternatives considered

1. **A full-column generator, plus a scheduler change that lets non-expression batch generators
   return fewer rows.** Seeding would need no new plumbing, since batch frames carry slot indices.
   But it changes the row-drop contract that only expression columns use today
   (`async_scheduler.py:2196-2202`), and drop accounting for every batch generator type. The
   cell-by-cell design reuses the existing per-row failure path, and its one engine change stays
   inside the scheduler's per-task context.
2. **A new `sampler_type`.** It needs row access and per-row parameters inside the sampler engine.
   Sampler columns are collapsed into one generator and reject `skip` (`config/base.py:116-124`).
3. **More Jinja filters** (a weighted pick, a k-sample). The output would still be text, draws still
   couldn't be keyed to the row, and an empty pool would still drop the row.
4. **A custom column.** It can't be part of a YAML or JSON config (Problem).

## Files

- **Config:** `config/column_configs.py`, `config/column_types.py`, `config/__init__.py`,
  `config/analysis/column_statistics.py`.
- **Engine:**
  - `engine/context.py` and `engine/dataset_builders/async_scheduler.py` (row index);
  - `engine/column_generators/generators/pool_sampler.py` (new),
    `engine/column_generators/utils/errors.py`, `engine/column_generators/registry.py`,
    `engine/column_generators/utils/generator_classification.py`;
  - `engine/validation.py` (reference check and storage warning).
- **Slurm:** `slurm/services/wiring.py`, `slurm/planning/resolution.py`, and
  `slurm/client/execution.py` for option (b).
- **Tests:**
  - `packages/data-designer-engine/tests/engine/dataset_builders/test_async_scheduler.py`;
  - new generator tests under `packages/data-designer-engine/tests/engine/column_generators/generators/`;
  - `packages/data-designer-engine/tests/engine/column_generators/test_registry.py`;
  - `packages/data-designer-engine/tests/engine/column_generators/utils/test_generator_classification.py`;
  - `packages/data-designer-engine/tests/engine/test_validation.py`;
  - `packages/data-designer-config/tests/config/analysis/test_column_statistics.py`;
  - config tests under `packages/data-designer-config/tests/config/`;
  - Slurm tests under `packages/data-designer-slurm/tests/`;
  - CLI tests under `packages/data-designer/tests/`.
- **Docs:**
  - `fern/versions/latest/pages/concepts/columns.mdx` (a section for the type, the column-type count
    at `:15`, and when to set `storage_encoding: json`);
  - `architecture/config.md` (the list of concrete column types);
  - `architecture/dataset-builders.md` (the row-index context variable).

## Delivery sequence

1. **This plan.** Settle the names, defaults and open questions.
2. **One implementation PR** (`Fixes #1201`): the row-index context variable and its accessor,
   config, generator, registration, statistics class, validation (reference check and storage
   warning), Slurm wiring, docs and tests, with the benchmark result in the PR description.
   - Multi-shard support is part of the PR: the allowlist entry, the storage rule, and the option for
     seeded draws chosen in open question 10 (Design, "Slurm").
   - If reviewers prefer, the row-index change can go first in its own PR.
   - Reconcile this plan with what ships before the PR merges.

## Test plan

- **Config:**
  - field validation, including `skip.value` with list output;
  - `required_columns`;
  - a YAML round trip through `DataDesignerConfigBuilder.from_config`;
  - `data-designer validate` reports a misspelled `source_column` and the storage warning;
  - `data-designer create` on a YAML config, since config-only use is the point.
- **Row index:**
  - a cell task sees its absolute index, and batch and from-scratch tasks see `None`;
  - the value is reset after each task and visible inside the threaded `agenerate`;
  - preview starts at 0;
  - a resumed run continues from the planned offsets.
- **Normalization:** one case per row of the Semantics table, plus each observed seed form from the
  table under "Pool normalization".
- **Draws:**
  - counts with and without replacement, for `num_samples` below, equal to and above the pool size;
  - weighted frequencies within tolerance over 10^4 seeded draws;
  - zero weights never drawn;
  - values come back as Python built-ins, and a mixed pool keeps each value's type.
- **Invalid pools:**
  - a run of 6 rows with `buffer_size=2` and one invalid pool returns 5 rows, and the log names the
    column and reason;
  - a run with 10–20% invalid pools returns only rows with valid pools; the PR records whether early
    shutdown triggered and how many rows came back (input to open question 8).
- **Seeding** (ordered seed sampling):
  - identical output for `buffer_size` 1, 3 and 1000;
  - identical output for the rows that aren't skipped when `skip.when` skips others;
  - identical output after resume;
  - seeded preview equal to the first rows of create;
  - two columns with the same seed differ;
  - unseeded runs differ.
- **Storage:** create, `load_dataset`, resume and JSONL export for mixed scalars, lists of dicts, and
  `[]`/`None`, with `storage_encoding: json`; and native storage for single-type pools.
- **Slurm:**
  - multi-shard planning accepts an unseeded `pool-sampler` column and requires
    `storage_encoding: json`;
  - seeded columns follow the chosen option: with (a), a clear planning error; with (b), two shards
    draw different values at the same local positions, and rerunning the same shard plan reproduces
    them.
- **Integration (no LLM):**
  - per-record list and weighted-dict pools from parquet, JSONL and DataFrame seeds;
  - a pool built by an earlier expression column;
  - `skip.when` and `propagate_skip`.
- **Registry, classification and profiling:** extend `test_registry.py:26-35` and
  `test_generator_classification.py:24-35`; the column appears in `to_report()`.
- **Benchmark:** as in Performance.

## Risks

- **Representation drift:** the forms a generator receives depend on pandas, pyarrow and the seed
  readers, whose nested-value handling can change between releases. The normalization tests pin the
  forms.
- **Context-variable misuse:** a generator must read the row index during its own call. The scheduler
  sets and resets it around each task.

## Open questions

1. **Names:** `pool-sampler`, `source_column` and `seed`, or alternatives such as `record-sampler`,
   `pool_column` and `random_seed`? `seed` overlaps the seed-dataset vocabulary.
2. **Defaults:** `num_samples` 1 and `return_scalar` false (proposed), or should `return_scalar`
   default to true when `num_samples` is 1?
3. **Storage default:** native Parquet with a validation warning (proposed), or JSON storage by
   default for this type? Should the warning cover every `pool-sampler` column, or only list output?
4. **DataFrame seeds deliver dicts as `(key, weight)` tuples.** Options:
   - (a) accept that form as weighted when every element is a pair of key and number (the prototype
     does);
   - (b) add `pool_format: auto | uniform | weighted`;
   - (c) make the DataFrame seed path keep dicts, as a separate fix;
   - (d) document that weighted pools need file seeds.
5. **Text pools:** parse JSON, then a Python literal, within a size limit (proposed; which limit?), or
   require object pools and make the seed readers keep mixed columns as objects?
6. **Row-index accessor:** internal at first (proposed), or public for plugins and custom columns,
   documented in `architecture/plugins.md`?
7. **Invalid pools:** drop the row (proposed), or fail the run?
8. **Early shutdown:** should invalid pools count toward it? Not counting them needs a way for a cell
   task to drop its row without reporting a failure.
9. **Invalid-pool logging:** one warning per dropped row (existing handling), or one aggregated count
   per reason, which needs a scheduler change?
10. **Seeded columns in multi-shard runs:** a per-shard RNG seed derived by the Slurm client (b,
    proposed), rejection (a), or a global row offset in the engine (c)? See Design, "Slurm".
11. **Performance:** if the benchmark shows the per-row task cost matters, is an inline `agenerate`
    acceptable for a CPU-only column?
12. **Empty or null pool:** `None` for scalar output and `[]` for list output (proposed), or always
    `None`?
