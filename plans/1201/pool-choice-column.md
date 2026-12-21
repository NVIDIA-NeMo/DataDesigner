---
date: 2026-12-07
authors:
  - eshwarprasadS
issue: https://github.com/NVIDIA-NeMo/DataDesigner/issues/1201
status: proposal
---

# Plan: `pool-choice` column for drawing from a pool held in each record

## Summary

Add a built-in column type, `pool-choice`, that draws values from a pool held in another column of
the same record. Each pool is an object, `{"values": [...], "weights": [...]}`, with one weight per
value (equal weights, such as `[1, 1, 1]`, for a uniform draw), and the column always returns a
list. The pool can come from the seed dataset or from an earlier column.

The column is a cell-by-cell generator. A row whose pool is invalid is dropped on its own. Invalid
pools don't count toward early shutdown, and they fail the run only when it produces no records.
Output is stored as JSON by default.

Draws come from numpy's global `RandomState`, as for sampler columns. v1 has no per-column seed, so
cell generators don't need their row index and the engine needs no change for it.

Delivery is one implementation PR after this plan.

Code citations are DataDesigner `main` @ `861a0828` (2026-12-03). Paths are relative to
`packages/data-designer-<pkg>/src/data_designer/` unless they start with `packages/`, `fern/`,
`architecture/` or `plans/`. "Observed" marks results of small no-LLM runs (probes) against
data-designer 1.0.1 (pandas 3.1.1), 1.1.0 and 1.2.0 (pandas 3.1.2), all with pyarrow 24.0.0, unless
a single version is named. "The prototype" is an unpublished full-column plugin implementation of an
earlier version of this proposal that some probes used. Decisions from the review of this plan are
listed under Open questions.

## Problem

Some pipelines keep a sampling pool in each record, and each output row draws from its own record's
pool. The pool differs between records, and its values may be weighted. DataDesigner has no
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

1. Per-record draws, uniform or weighted, from a pool object in each record, expressible in a
   config file and run with `data-designer create`.
2. An empty pool keeps the row; an invalid pool drops only its row and doesn't count toward early
   shutdown.
3. Drawn values are stored and read back exactly as the column drew them (JSON storage by default).
4. Works with `skip.when`, `propagate_skip`, preview and resume, like other single-column types.

## Non-goals

- **Sampling from other rows**, such as few-shot examples drawn across records. It needs rows
  beyond the current record, which is a different problem; it would be a separate proposal.
- **A per-column or run-level seed.** v1 makes no promise of identical draws across runs, buffer
  sizes or Slurm shard layouts; the existing from-scratch samplers, `category` included, don't make
  that promise either (review of this plan). `RunConfig` has no run-level seed, and samplers draw
  from numpy's global `RandomState` (`engine/sampling_gen/utils.py:39-40`,
  `engine/sampling_gen/generator.py:66`).
- **Changes to the existing `sampler` column.**
- **Changes to the seed readers.** Nested objects that vary across rows are rewritten when a seed is
  read (Design, "Seed data"). The column doesn't work around that; the docs show how to pass such
  values as JSON strings. A follow-up could let users mark a seed column as JSON, so the reader
  keeps nested objects as written and tool definitions can be given and returned as objects
  (suggested by nabinchha); that is separate reader work.
- **Row growth or fan-out.**
- **Distribution statistics for the column.** It reports the general column statistics (Design,
  "Profiling and introspection").

## User-facing API

```yaml
columns:
  - name: region
    column_type: pool-choice
    source_column: geography_pool   # each cell: {"values": [...], "weights": [...]}
    num_samples: 1                  # returns a one-element list, such as ["east"]

  - name: sampled_tools
    column_type: pool-choice
    source_column: tool_list        # each cell: {"values": ["<tool definition as a JSON string>", ...], "weights": [...]}
    num_samples: 2                  # without replacement by default
```

Seed rows for these columns, as JSONL (tool definitions abridged):

```jsonl
{"geography_pool": {"values": ["east", "west"], "weights": [8, 2]}, "tool_list": {"values": ["{\"name\": \"search_issues\", ...}", "{\"name\": \"get_file\", ...}"], "weights": [1, 1]}}
{"geography_pool": {"values": ["north", "south"], "weights": [1, 1]}, "tool_list": {"values": ["{\"name\": \"create_comment\", ...}"], "weights": [1]}}
```

The same `geography_pool` pools from a DataFrame seed (Design, "Seed data"):

```python
seed = pd.DataFrame(
    {
        "geography_pool": [
            {"values": ["east", "west"], "weights": [8, 2]},
            {"values": ["north", "south"], "weights": [1, 1]},
        ]
    }
)
builder.with_seed_dataset(dd.DataFrameSeedSource(df=seed))
builder.add_column(dd.PoolChoiceColumnConfig(name="region", source_column="geography_pool"))
```

| Field | Default | Notes |
|---|---|---|
| `source_column` | required | column holding each record's pool object |
| `num_samples` | 1 | at least 1 |
| `replace` | `false` | without replacement, draws `min(num_samples, eligible positions)`; a position is eligible unless its weight is 0 |
| `storage_encoding` | `json` | the field every column inherits (`config/base.py:111-114`), with a different default for this type; `null` keeps native Parquet storage (Design, "Storage") |

## Semantics

| Source cell | Result |
|---|---|
| `{"values": [...], "weights": [...]}`, one weight per value | weighted draw; weights are relative, as in the `category` sampler (`config/sampler_params.py:75-80`), so equal weights give a uniform draw, and a zero weight excludes its position |
| `{"values": [], "weights": []}` | `[]`; the row is kept |
| `weights` missing, null, not an array, or not the same length as `values`, or with a weight that is negative, infinite, `NaN` or not a number | invalid; the row is dropped (Design, "Errors") |
| nonempty `values` with every weight 0 | invalid, as in the `category` sampler (`config/sampler_params.py:79`) |
| anything else: a null cell, text (JSON text included), a list, an object whose `values` is missing or not an array (a list, tuple or numpy array), or with keys other than `values` and `weights` | invalid |

- The column draws positions. Without replacement it draws `min(num_samples, eligible positions)`
  of them, so two draws from `{"values": ["a", "b"], "weights": [0, 2]}` return `["b"]`, and a list
  with duplicate values can still return the same value twice. With replacement it draws
  `num_samples` eligible positions.
- The output is always a list of the drawn values in draw order, as Python built-ins (Design,
  "Storage"). With `num_samples: 1` it is a one-element list, such as `["east"]`. A row skipped by
  `skip.when` gets `skip.value`, which must be `None` (Design, "Config").
- `values` can hold any JSON-representable values. Nested objects that vary across rows should be
  given as JSON strings; the column returns the selected strings as supplied (Design, "Seed data").

## Design

### Config

`PoolChoiceColumnConfig(SingleColumnConfig)` in `config/column_configs.py`:

- `column_type: Literal["pool-choice"]`, plus the fields in the table above.
- `storage_encoding` is redeclared with the default `"json"`. It keeps the inherited type,
  `Literal["json"] | None` (`config/base.py:111-114`).
- Validators:
  - `source_column` must differ from `name`;
  - `skip.value` must be `None`. It can only be a scalar (`config/base.py:50-53`), and a scalar
    among lists would break the list output and couldn't be stored natively (Design, "Storage").
    Expression columns coerce `skip.value` to their dtype for the same reason
    (`config/column_configs.py:457-471`).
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

- `PoolChoiceCellGenerator(ColumnGeneratorCellByCell[PoolChoiceColumnConfig])` goes in a new
  `engine/column_generators/generators/pool_choice.py`. The base class is documented for "a
  per-row transform" (`engine/column_generators/generators/base.py:320-345`).
- `generate(data: dict) -> dict` checks `data[source_column]` against the Semantics table, draws
  positions, and writes `data[name]`. Drawing positions keeps each value's own type; drawing values
  directly would convert a mixed pool to one numpy dtype (observed with numpy 2.5.5:
  `np.random.choice([1, "a"])` returns `np.str_('a')`).
- Register it in `engine/column_generators/registry.py:45-57` and add it to the DAG column types in
  `engine/column_generators/utils/generator_classification.py:17-27`.
- The scheduler gives each cell task a copy of its row (`_run_cell`, `async_scheduler.py:2343-2385`).
  The default `agenerate` runs `generate` in a worker thread (`base.py:135-143`).
- numpy is imported through `data_designer.lazy_heavy_imports`, per AGENTS.md ("Fast imports").

### Randomness

- Draws use `check_random_state(None)`, which returns numpy's global `RandomState`
  (`engine/sampling_gen/utils.py:39-40`). Sampler columns draw from the same object:
  `SamplerColumnGenerator` builds its generator without a `random_state`
  (`engine/column_generators/generators/samplers.py:56-61`), which then calls `check_random_state`
  (`engine/sampling_gen/generator.py:66`), and the `category` sampler draws with
  `rng.choice(values, size=num_samples, p=weights)`
  (`engine/sampling_gen/data_sources/sources.py:133`).
- Every draw from numpy's global `RandomState` holds its bit generator's lock
  (`engine/sampling_gen/utils.py:51-58`), so rows drawing in worker threads take turns.
- There is no `seed` field. Seeding numpy in the process (`np.random.seed`) makes sampler output
  repeatable (`architecture/sampling.md:72`), but this column's rows draw in worker threads, in
  scheduling order, so v1 doesn't promise repeatable draws (Non-goals).

### Errors

`generate` raises `PoolChoiceError` for an invalid pool: a new `DataDesignerError` subclass in
`engine/column_generators/utils/errors.py`, next to the other generator errors (`:9-18`). Its message
names the column, the reason and a truncated repr of the pool. With JSON storage, the generator also
raises it when a drawn value is one that JSON storage can't hold, and the reason names the value's
type (Design, "Storage").

Today the scheduler treats `DataDesignerError` as an expected non-retryable error
(`async_scheduler.py:2702-2711`): it logs a warning for each failed task and, for a cell task, drops
only that row (`:2079-2104`). Observed (data-designer 1.0.1): a cell-by-cell custom column that
raised on one of 6 rows, with `buffer_size=2`, dropped only that row and returned 5; the prototype,
raising on the same row, dropped its whole row group and returned 4.

Each such failure also counts toward early shutdown, in a window of the last 10 task outcomes across
all columns, successes included (`:317`, `:1803-1812`, `:2021`, `:2052-2053`). Expression columns'
row drops don't count, because they happen inside a successful batch task (`:2450-2480`). If the
failure share reaches the threshold (0.5 by default, `config/run_config.py:48-66`), the run stops,
keeps the row groups completed so far and returns a partial dataset; it raises only when no records
were produced (`async_scheduler.py:1380-1390`;
`packages/data-designer/src/data_designer/interface/data_designer.py:322`). Slurm runs turn early
shutdown off by default (`slurm/planning/resolution.py:63-72`). Observed in review (1.1.0): with 15
invalid pools clustered at the start of a 100-row input and `buffer_size=25`, the current path saved
10 of the 85 valid rows; with the same 15 spread out (every 7th row), or with early shutdown
disabled, it saved all 85.

The scheduler handles `PoolChoiceError` differently (agreed in review):

- it drops only the row, as today (`async_scheduler.py:2099-2100`);
- it doesn't add the outcome to the early-shutdown window (`:2052-2053`);
- it logs a warning the first time each reason appears for the column, instead of one per row
  (`:2085-2089`);
- a run that produces zero records fails, with the column and its first rejection reason in the
  error. The scheduler already keeps the run's first non-retryable error, and the interface raises
  it when a run produces zero records (`async_scheduler.py:2083-2084`;
  `packages/data-designer/src/data_designer/interface/data_designer.py:329-334`). That error can
  come from another column, so the scheduler also keeps the first rejection, and the zero-records
  error names it.

The zero-records check covers the whole run, unlike the expression column's rule, which fails when
every row of one batch is dropped (`engine/column_generators/generators/expression.py:100-104`), so
`buffer_size` doesn't decide whether the run succeeds. A misspelled `source_column` is caught before
the run, by validation.

### Validation

No existing check covers `source_column` (`engine/validation.py:65-89`): a misspelled one passes
`data-designer validate` and fails when the run starts
(`engine/dataset_builders/utils/execution_graph.py:98-103`). The plan adds a check that it names a
known column, reported as `ViolationType.INVALID_REFERENCE` (`engine/validation.py:42`).

### Seed data

What a generator receives for a pool (observed, 1.2.0):

| Pool in the seed | DataFrame seed | parquet seed | JSONL seed |
|---|---|---|---|
| object with one weight per value | dict; `values` is a numpy object array, `weights` a numpy integer array | same | same |
| nested objects in `values` that vary across rows, such as tool definitions with different `inputSchema`s | the whole cell as a Python repr string, so invalid | dict; the nested objects are merged across rows and padded with `None` | same as parquet; after `create()` and `load_dataset()`, an integer `default` of `10` also came back as `'10'` |
| the same nested objects as JSON strings in `values` | unchanged | unchanged | unchanged |
| values of mixed types, such as `[1, "two", 3.5]` | values as strings (`'1'`, `'two'`, `'3.5'`) | pandas can't write the seed file | values JSON-encoded as strings |

- The generator accepts `values` and `weights` as lists, tuples or numpy arrays.
- The column can't tell when a seed reader has rewritten nested or mixed-type values. For nested
  objects, the docs show the JSON-string form: the column returns the selected strings unchanged,
  and a caller can `json.loads` them. The storage test in the Test plan checks this for tool
  definitions.
- Observed (1.2.0), with the DataFrame example under User-facing API, 200 records and a throwaway
  object-only custom column following these semantics: all 200 rows kept, each value drawn from its
  own row's pool (east 85, west 15, north 52, south 48).

### Storage

The column returns Python built-ins at every level: numpy arrays and tuples become lists, and numpy
scalars become Python scalars. DataDesigner's JSON storage codec accepts only `None`, strings,
booleans, integers, finite floats, lists and string-keyed dicts
(`config/utils/storage_encoding.py:272-285`).

Create writes each row group to Parquet, and a column needs one Arrow type. Values of different types
in different rows (`1` and `"two"`), or lists next to scalars, can't be stored natively; dicts with
different keys are stored as one struct, with missing fields as nulls (observed with pyarrow 24.0.0).
A failed write raises `ArtifactStorageError` (`engine/storage/artifact_storage.py:317-352`), which
checkpointing logs at ERROR without writing that row group, and the run continues
(`async_scheduler.py:1656-1660`). Preview writes nothing to disk (`dataset_builder.py:613-614`), so it
doesn't surface the problem. This row-group loss applies to every column type; the plan doesn't
change it.

Observed in review (1.1.0): with native storage and `buffer_size=2`, a pool of mixed integers and
strings lost a two-row group in create, while preview showed every draw; with JSON storage all four
rows were kept and `1` came back as an integer. Tool definitions with different `inputSchema`s,
drawn two at a time, came back padded with the other tools' properties as `null` under native
storage, and a row group was lost where nested types clashed.

So `storage_encoding` defaults to `json` for this column (agreed in review), and
`storage_encoding: null` keeps native Parquet storage, for output whose type is fixed. With JSON
storage, a drawn value that the codec can't hold after the conversion above, such as a `datetime`,
a `Decimal`, bytes or `NaN`, drops its row with a warning naming the type (Design, "Errors"), instead
of failing the row group's write. Validation has no storage warning for this column.

### Profiling and introspection

- **Profiling:** add `PoolChoiceColumnStatistics(GeneralColumnStatistics)`, with
  `column_type: Literal["pool-choice"]`, to `ColumnStatisticsT` and `DEFAULT_COLUMN_STATISTICS_MAP`
  (`config/analysis/column_statistics.py:392-414`). Without it the column's statistics carry
  `column_type="general"` (`:79`), and the report includes only display-order types
  (`config/analysis/utils/reporting.py:49-52`, `:103-104`), so the column would be left out of
  `to_report()`. Custom, embedding and image columns fall back the same way today; plugins get a
  generated class (`config/analysis/column_statistics.py:416-429`).
- **A statistics warning that isn't a storage problem:** observed (1.2.0), when the drawn values are
  objects whose nested fields have different types across rows (a `default` of `10` in one tool and
  `"all"` in another), the statistics step logs "Unable to convert the dataset to a PyArrow backend"
  for the column and infers the reported types from the first non-null value
  (`engine/analysis/dataset_profiler.py:105-123`). In the same runs every value was read back
  exactly. With the tool definitions given as JSON strings, the warning didn't appear.
- **Agent introspection:** `data-designer agent types columns` lists the types in `ColumnConfigT` and
  shows the first paragraph of each config class's docstring (`architecture/agent-introspection.md`).
  That paragraph should describe the column well enough for an agent to choose it. Observed
  (data-designer 1.0.1): the prototype's config class was listed with its docstring line.

### Slurm

Slurm keeps its own list of built-in column types, `builtin_columns`
(`slurm/services/wiring.py:1003-1015`), and treats any other type as unrecognized (`:1016-1024`). The
implementation PR adds `pool-choice` there.

Multi-shard runs accept only the types in `_SHARDABLE_COLUMN_TYPES`
(`slurm/planning/resolution.py:50-62`; #1113 covers plugin and custom types), and
`_validate_sharding_constraints` (`:326-367`) holds the other multi-shard rules. Supporting
`pool-choice` there means adding it to the allowlist, since each draw needs only its own row's pool,
and rejecting `storage_encoding: null` for it in multi-shard runs. Shard outputs must have identical
schemas to be merged (`slurm/state/collection_schema.py:44-56`), and natively stored values whose
types depend on the data could differ between shards and fail the merge after every shard has run.
Requiring `weights` (open question 13) avoids one such failure, reproduced in review: one shard had
only null weights and another had numeric lists (nabinchha).

### Performance

The column runs one scheduler task per row, plus a worker-thread hop with the default `agenerate`,
and each draw takes the global `RandomState`'s lock. DataDesigner's docs recommend full-column
generation for vectorized work that doesn't call an LLM
(`fern/versions/latest/pages/concepts/custom_columns.mdx:79`); this column is per-row by nature, and
cell-by-cell is what gives it per-row failure handling. The implementation PR benchmarks 10^5 and
10^6 rows, with the threaded and an inline `agenerate`, against the full-column prototype, including
a workload with several `pool-choice` columns per record. If the thread hop dominates, `agenerate`
can call `generate` inline, which is safe for a short CPU-only call (open question 11). None of this
has been measured yet.

## Alternatives considered

1. **A full-column generator, plus a scheduler change that lets non-expression batch generators
   return fewer rows.** It changes the row-drop contract that only expression columns use today
   (`async_scheduler.py:2196-2202`), and drop accounting for every batch generator type. The
   cell-by-cell design reuses the existing per-row failure path; its scheduler change is limited to
   how one error type is counted and logged.
2. **A new `sampler_type`.** It needs row access and per-row parameters inside the sampler engine.
   Sampler columns are collapsed into one generator and reject `skip` (`config/base.py:116-124`).
3. **More Jinja filters** (a weighted pick, a k-sample). The output would still be text, and an
   empty pool would still drop the row.
4. **A custom column.** It can't be part of a YAML or JSON config (Problem).
5. **Several pool formats**, as in the first version of this plan: lists drawn uniformly,
   value-to-weight dicts, and a `pool_format` setting for `(key, weight)` pairs. Seed readers deliver
   a dict as a dict or as pairs depending on the seed type and the keys used (observed in review: in
   a 200-row JSONL, dicts using 2 of 50 possible keys arrived as pairs, and dicts using 3 of 10 keys
   as dicts padded with `None`), and pairs can't be told apart from a uniform list of pairs. One
   object shape removes the ambiguity.
6. **Accepting JSON text cells.** The column would parse text into the pool object. Taking objects
   only keeps one input form; values that must round-trip exactly go into `values` as JSON strings
   instead (Design, "Seed data").
7. **Optional weights**, uniform when `weights` is omitted or null, as in the previous revision of
   this plan. A seed could then mix conventions across rows. From a DataFrame seed, when some rows
   omit `weights`, every row's pool arrives as a list of `(key, value)` pairs with the weights as
   strings (observed, 1.1.0 and 1.2.0). nabinchha reproduced a multi-shard merge failure when one
   shard had only null weights and another had numeric lists (Design, "Slurm"). Required weights
   cost a list of ones in every uniform pool.

## Files

- **Config:** `config/column_configs.py`, `config/column_types.py`, `config/__init__.py`,
  `config/analysis/column_statistics.py`.
- **Engine:**
  - `engine/dataset_builders/async_scheduler.py` (rejection handling);
  - `engine/column_generators/generators/pool_choice.py` (new),
    `engine/column_generators/utils/errors.py`, `engine/column_generators/registry.py`,
    `engine/column_generators/utils/generator_classification.py`;
  - `engine/validation.py` (reference check).
- **Slurm:** `slurm/services/wiring.py`, `slurm/planning/resolution.py`.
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
    at `:15`, the pool shape with one weight per value and equal weights for a uniform draw, JSON
    strings for nested values and that the selected strings come back as supplied, and the
    `storage_encoding: null` opt-out);
  - `architecture/config.md` (the list of concrete column types);
  - `architecture/dataset-builders.md` (rejections that drop a row outside the early-shutdown
    window).

## Delivery sequence

1. **This plan.** Settle the names, defaults and open questions.
2. **One implementation PR** (`Fixes #1201`): config, generator, scheduler rejection handling,
   registration, statistics class, validation (reference check), Slurm wiring (the built-in list,
   the multi-shard allowlist and its storage rule), docs and tests, with the benchmark result in the
   PR description. Reconcile this plan with what ships before the PR merges.

## Test plan

- **Config:**
  - field validation, including `skip.value`;
  - `storage_encoding` defaults to `json` and accepts `null`;
  - `required_columns`;
  - a YAML round trip through `DataDesignerConfigBuilder.from_config`;
  - `data-designer validate` reports a misspelled `source_column`;
  - `data-designer create` on a YAML config, since config-only use is the point.
- **Shape:** one case per condition in the Semantics table, including a missing and a null
  `weights`, plus each observed seed form from the table under "Seed data".
- **Draws:**
  - counts with and without replacement, for `num_samples` below, equal to and above the number of
    eligible positions;
  - two draws without replacement from `{"values": ["a", "b"], "weights": [0, 2]}` return `["b"]`;
  - weighted frequencies within tolerance over 10^4 draws;
  - zero weights never drawn;
  - `num_samples: 1` returns a one-element list;
  - values come back as Python built-ins at every level, and a mixed pool keeps each value's type.
- **Invalid pools:**
  - a run of 6 rows with `buffer_size=2` and one invalid pool returns 5 rows, and the warning names
    the column and reason;
  - 15 invalid pools clustered at the start of a 100-row input with `buffer_size=25` keep all 85
    valid rows, without early shutdown;
  - repeated rejections with the same reason log one warning for the column;
  - a run where every pool is invalid fails with an error naming the column and the first reason.
- **Storage:**
  - the MCP case from review: 4 seed rows, each an MCP server with 3 tools whose `inputSchema`s
    differ (one tool's `limit` is an integer with default `10`, another's a string with default
    `"all"`), given as JSON strings in `values`, with weights of 1. Draw 2 tools without
    replacement, run `create()` with 8 records and `buffer_size=2`, then `load_dataset()` and a JSONL
    export, from JSONL, parquet and DataFrame seeds. Check that the retained source pool and both
    selected tools come back identical, nested input schemas included, as text and after
    `json.loads`. Observed (1.2.0), with a throwaway object-only custom column following these
    semantics: 8 of 8 pools and 16 of 16 tools for each seed type, exports included. With the tool
    definitions as objects inside `values` (JSONL seed): 0 of 8 pools and 0 of 16 tools;
  - create, `load_dataset`, resume and JSONL export for mixed scalars, lists of dicts and `[]` with
    the default JSON storage, and native storage (`storage_encoding: null`) for single-type pools;
  - a drawn value that JSON storage can't hold (for example `NaN`) drops its row with a warning
    naming the type.
- **Slurm:** multi-shard planning accepts a `pool-choice` column and rejects
  `storage_encoding: null` for it.
- **Integration (no LLM):**
  - per-record weighted pools, and uniform pools written as equal weights, from parquet, JSONL and
    DataFrame seeds, including the DataFrame example under User-facing API;
  - a pool object built by an earlier custom column;
  - `skip.when` and `propagate_skip`.
- **Registry, classification and profiling:** extend `test_registry.py:26-35` and
  `test_generator_classification.py:24-35`; the column appears in `to_report()`.
- **Benchmark:** as in Performance.

## Risks

- **Representation drift:** the forms a generator receives depend on pandas, pyarrow and the seed
  readers, whose nested-value handling can change between releases. The seed-form tests pin the
  forms.
- **Rewritten nested values:** seed readers rewrite nested objects that vary across rows before the
  column runs (Design, "Seed data"), and the column can't tell. The docs show the JSON-string form.

## Open questions

Resolved in the review of this plan:

- **1. Names:** `pool-choice`, with `source_column`, and no `seed` in v1 (proposed by nabinchha).
- **2. Defaults:** `num_samples` 1. `return_scalar` is dropped; the output is always a list
  (proposed by nabinchha).
- **3. Storage default:** JSON storage by default with recursive conversion, `storage_encoding: null`
  as the native opt-out, and a row whose value JSON can't hold dropped with a warning naming the
  type (agreed with andreatnvidia). Validation has no storage warning.
- **4. DataFrame seeds deliver dicts as `(key, weight)` tuples:** replaced by one input shape,
  `{"values": [...], "weights": [...]}` (proposed by nabinchha). The `pool_format` setting proposed
  in the thread with andreatnvidia is dropped. With `weights` required (13), every valid pool has
  the same keys, so DataFrame seeds need no extra rule.
- **5. Text pools:** objects only, and the column parses no text (nabinchha's one input shape). For
  nested values that vary across rows, `values` holds JSON strings, which the column returns as
  supplied (proposed in the reply to that review, agreed by nabinchha). Marking a seed column as
  JSON so the reader keeps nested objects is separate reader work (nabinchha).
- **6. Row-index accessor:** not needed; without `seed`, cell generators don't need their row index
  (follows from 1).
- **7. Invalid pools:** drop the row; a run that produces zero records fails, with the column and the
  first rejection reason in the error (agreed with andreatnvidia).
- **8. Early shutdown:** invalid pools stay out of the early-shutdown window (agreed with
  andreatnvidia).
- **9. Invalid-pool logging:** a warning the first time each reason appears for the column (agreed
  with andreatnvidia).
- **10. Seeded columns in multi-shard runs:** not applicable without `seed` (follows from 1).
- **12. Empty or null pool:** an empty pool, `{"values": [], "weights": []}`, gives `[]` (proposed
  by nabinchha). A null cell isn't the shape, so it is invalid; rows without a pool can be skipped
  with `skip.when` (decided in the previous revision, not discussed in review).
- **13. Weights:** required, one per value; a uniform pool is written as equal weights, such as
  `[1, 1, 1, 1]`, and a missing or null `weights` is invalid. This avoids the multi-shard merge
  failure when one shard had only null weights and another had numeric lists (Design, "Slurm"), at
  the cost of a list of ones in every uniform pool (proposed by nabinchha, agreed in review).

Still open:

- **11. Performance:** if the benchmark shows the per-row task cost matters, is an inline `agenerate`
  acceptable for a CPU-only column?

## Delivered

The implementation follows this plan: `PoolChoiceColumnConfig` with `source_column`, `num_samples`,
`replace`, and `storage_encoding` defaulting to `json`; a cell-by-cell `PoolChoiceCellGenerator`;
`PoolChoiceColumnStatistics`; a `source_column` reference check in engine validation; and
`PoolChoiceError` handling in the scheduler (row drop, one warning per column and reason, no
early-shutdown contribution, first rejection surfaced when a run produces zero records). Multi-shard
Slurm runs accept the column with JSON storage and reject `storage_encoding: null`.

Measured on a Windows dev box with a 10-value weighted pool and two draws per row: about 18k rows/s
for 10^5 rows calling `generate` inline. Draws serialize on numpy's global `RandomState` lock, so the
default worker-thread hop does not increase draw throughput; `agenerate` keeps the base
implementation (question 11 stays open).
