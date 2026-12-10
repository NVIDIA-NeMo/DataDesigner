---
date: 2026-12-09
issue: 1179
status: proposal
---

# Plan: Domain-specific persona datasets

A recipe should be able to sample one person from the Japanese finance dataset and another from the general Japanese dataset. Add an optional `domain` to the existing `PERSON` sampler and `download personas` command. The pair selects the published dataset. The locale still controls Japanese value normalization and the `locale` on each returned person. [Issue #1179](https://github.com/NVIDIA-NeMo/DataDesigner/issues/1179)

## Proposed interface

```sh
data-designer download personas --locale ja_JP
data-designer download personas --locale ja_JP --domain finance
```

```python
import data_designer.config as dd

general = dd.PersonSamplerParams(locale="ja_JP")
finance = dd.PersonSamplerParams(
    locale="ja_JP",
    domain="finance",
    select_field_values={"personal_income": ["50万円未満"]},
)
```

## First release and local storage

NGC lists `nemotron-personas-finance-dataset-ja_jp:1.0.0` and the general `nemotron-personas-dataset-ja_jp:0.0.2` in `nvidia/nemotron-personas`. Both of those versions list `ja_JP.parquet`. This plan assumes the NGC publisher will rename the file inside the finance resource to `ja_JP_finance.parquet`, following `<locale>_<domain>.parquet` for domain-specific datasets. Once NGC lists the renamed file, enable Japanese finance in DataDesigner. The CLI can then install both files by basename in the existing flat `datasets/` directory. [Finance release files](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemotron-personas/resources/nemotron-personas-finance-dataset-ja_jp/files?version=1.0.0) · [General release files](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemotron-personas/resources/nemotron-personas-dataset-ja_jp/files?version=0.0.2) · [Current installer](../../packages/data-designer/src/data_designer/cli/services/download_service.py#L99)

| Selection | Expected filename in NGC | Reader identifier | Installed path relative to the managed-assets root |
| --- | --- | --- | --- |
| `ja_JP`, domain omitted | `ja_JP.parquet` | `ja_JP` | `datasets/ja_JP.parquet` |
| `ja_JP`, `finance` | `ja_JP_finance.parquet` | `ja_JP_finance` | `datasets/ja_JP_finance.parquet` |

The managed NGC schema lists `first_name` and `last_name` as strings and `age` as an integer. These supply the person sampler's required source fields. The engine attaches `locale`. The example above uses a documented annual personal income category (under ¥500,000). Preserve the Japanese labels when filtering. [Managed finance schema](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemotron-personas/resources/nemotron-personas-finance-dataset-ja_jp) · [Required fields](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/entities/dataset_based_person_fields.py#L15)

| Finance fields in the managed schema | Proposed sampling behavior |
| --- | --- |
| Structured attributes such as `personal_income`, `household_financial_assets` and `financial_literacy` | Return by default. Treat income, asset bands and scores as published categorical strings. |
| Narrative fields such as `financial_behavior_persona`, `financial_concerns_persona` and `financial_plan` | Return when `with_synthetic_personas=True`. |

## Implementation sequence

### 1. Resolve and install a published pair

Keep a small catalog in `data-designer-config`. Map each published pair to its NGC resource and unique filename stem. Use that stem as the reader identifier and append `.parquet` for the expected NGC filename, local install and status check. Keep the CLI's latest-version download behavior. For finance, require the exact expected file in staging and verify its required columns before atomically replacing the installed copy on the destination filesystem. If the bundle contains only the old `ja_JP.parquet`, report the expected filename and leave the installed files intact.

General bundles can contain auxiliary Parquet files. Continue installing them by basename. Before moving any files, reject a bundle if any destination is the registered filename of a different pair. This keeps independent refreshes safe in the flat directory. [Persona repository](../../packages/data-designer/src/data_designer/cli/repositories/persona_repository.py#L41) · [Existing multi-file download test](../../packages/data-designer/tests/cli/services/test_download_service.py#L139)

Use the same managed-assets root and relative path for CLI installation, installed-status checks and the default local reader. Today the CLI derives its path from the config directory, while the reader also honors `DATA_DESIGNER_MANAGED_ASSETS_PATH`. Honor that override in the CLI and retain the `DATA_DESIGNER_HOME/managed-assets` default. A Python caller with an explicit `managed_assets_path` can point the CLI at the same directory using the environment override. [CLI root](../../packages/data-designer/src/data_designer/cli/services/download_service.py#L34) · [Configured root](../../packages/data-designer-config/src/data_designer/config/utils/constants.py#L273)

Use `--domain` to scope listing, interactive selection, repeated `--locale` arguments, `--all` and `--dry-run` to published pairs. Omitting it keeps the existing general-locale selection. Validate the whole selection before downloading and include the domain in status and preview messages.

### 2. Load the selected dataset

Add `domain: str | None = None` to `PersonSamplerParams`. Validate the pair from metadata without opening a file. Use the same catalog wherever the engine currently gates loading by locale. Resolve default and conditional parameters independently. Include the selected asset and the existing persona-output mode in the generator cache key. For general recipes, preserve the existing keys. Exclude `domain` from `generator_kwargs` so it cannot become a DuckDB row filter. [Sampler parameters](../../packages/data-designer-config/src/data_designer/config/sampler_params.py#L517) · [Engine setup](../../packages/data-designer-engine/src/data_designer/engine/column_generators/generators/samplers.py#L43) · [Generator loading](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/people_gen.py#L181)

Keep the one-argument `PersonReader.get_dataset_uri` hook. The built-in generator passes the catalog identifier to that hook and uses the original locale for normalization. For general datasets, existing injected loaders still receive only `locale=`, and injected generators keep the `generate_samples(size, evidence)` call. On first access to a missing local asset, report its path and pair-specific download command. Preserve the cause of failures from custom readers and query execution. [Reader hook](../../packages/data-designer-engine/src/data_designer/engine/resources/person_reader.py#L40) · [Query path](../../packages/data-designer-engine/src/data_designer/engine/resources/managed_dataset_generator.py#L42)

### 3. Expose and discover finance fields

Reuse the common person fields. Record the finance-specific default and opt-in additions and the filterable source columns in the finance entry. Use that selection in DuckDB projection and in final person-record assembly. Keep optional fields that are absent or entirely null in the sampled batch out of the result. Validate `select_field_values` from the metadata even when conditional sampler setup runs before a reader exists. A finance-only filter on a general person should identify the unsupported field and pair. A finance recipe can filter on an opt-in field while omitting it from its output. [Conditional setup](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/column.py#L79) · [Filter validation](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/data_sources/sources.py#L161) · [Projection](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/people_gen.py#L133) · [Final assembly](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/entities/person.py#L122)

Have `agent state persona-datasets` and `agent context` report the domain and installation status for each pair. Let the person-schema helper accept the same optional domain and inspect the selected file using the sampler's field groups. Keep its existing locale-only invocation. [Agent inventory](../../packages/data-designer/src/data_designer/cli/utils/agent_introspection.py#L208) · [Schema helper](../../skills/data-designer/scripts/get_person_object_schema.py#L24)

### 4. Update the documentation in the implementation PR

- Update the Person Sampling guide’s CLI and direct NGC instructions. Show how to download general Japanese and Japanese finance, including the direct NGC resource name and the two installed filenames. The current manual copy command matches only general resource directories. Add `domain` to the configuration table and a runnable recipe that filters on `personal_income`, reads `household_financial_assets` and shows when `financial_concerns_persona` is returned. [Person Sampling guide](../../fern/versions/latest/pages/concepts/person_sampling.mdx)
- Add the finance download example to `data-designer download personas --help`. Document `domain` on `PersonSamplerParams`, including that omitting it selects the general dataset. [CLI command](../../packages/data-designer/src/data_designer/cli/commands/download.py) · [Sampler parameter reference](../../packages/data-designer-config/src/data_designer/config/sampler_params.py)
- Update the dataset-building skill’s person-sampling reference with the domain-aware schema inspection command so recipe authors can see the fields available in the selected file. [Skill reference](../../skills/data-designer/references/person-sampling.md)

## Acceptance checks

- Use fixture NGC bundles containing `ja_JP.parquet` (general) and `ja_JP_finance.parquet` (finance), plus a general-only auxiliary file. Test both install orders under an overridden managed-assets root. After each install, check the flat paths, contents, agent inventory and schema discovery. Refresh each pair and verify the other file is intact.
- Exercise a finance refresh from an old bundle containing only `ja_JP.parquet`, and a general bundle containing an auxiliary file named `ja_JP_finance.parquet`. Both cases should fail before modifying either installation.
- Run one recipe against small, distinguishable Japanese Parquet fixtures. Use the income filter from the example, read `household_financial_assets` from the resulting finance person and check that `financial_concerns_persona` follows the narrative flag. Verify source rows, `locale == "ja_JP"` and sex-label normalization for both columns.
- Exercise the finance selection in conditional parameters and with narrative output on and off. Cover a filter on an omitted narrative, validation before download, an unsupported pair and a missing local finance file.
- Load a serialized locale-only recipe with an existing custom reader. Exercise a locale-only injected loader and a generator that implements the original two-argument sampling interface.

Record the first NGC version that lists `ja_JP_finance.parquet`. Follow the revised guide to install both datasets and run its published recipe as the release smoke test. Keep the automated tests on local fixtures. Additional domains can supply their own resource and field metadata. A full schema registry for historical datasets is tracked separately. [Schema proposal #573](https://github.com/NVIDIA-NeMo/DataDesigner/issues/573)
