---
date: 2026-12-09
issue: 1179
status: in-progress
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

Use `--domain` to scope listing, interactive selection, repeated `--locale` arguments, `--all` and `--dry-run` to published pairs. Plain `data-designer download personas --list` lists general datasets and prints a discovery hint, for example `List finance datasets: data-designer download personas --list --domain finance`. Validate the whole selection before downloading and include the selected domain in status and preview messages.

Store the NGC release version and its published compressed download size in the catalog for each pair. Use the version’s reported download size in bytes to format the same estimate for `--list`, `--dry-run` and the `size` field in agent inventory. Those views can read the catalog offline. Refresh the estimate when updating the catalog to a new release. [Download listing](../../packages/data-designer/src/data_designer/cli/controllers/download_controller.py#L35) · [Agent inventory](../../packages/data-designer/src/data_designer/cli/utils/agent_introspection.py#L208)

### 2. Load the selected dataset

Add `domain: str | None = None` to `PersonSamplerParams`. Validate the pair from metadata without opening a file. Use the same catalog wherever the engine currently gates loading by locale. Resolve default and conditional parameters independently. Include the selected asset and the existing persona-output mode in the generator cache key. For general recipes, preserve the existing keys. Exclude `domain` from `generator_kwargs` so it cannot become a DuckDB row filter. [Sampler parameters](../../packages/data-designer-config/src/data_designer/config/sampler_params.py#L517) · [Engine setup](../../packages/data-designer-engine/src/data_designer/engine/column_generators/generators/samplers.py#L43) · [Generator loading](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/people_gen.py#L181)

Preserve the version 2 config fingerprint for interrupted person recipes. During fingerprint normalization, omit `domain` when its value is `None` in a managed person column’s `params` and in each `conditional_params[condition]`. Hash every selected domain in its original position. Scope this rule to managed person parameters so other nulls and plugin-owned fields retain their identity. Resume policies `ALWAYS` and `IF_POSSIBLE` can then recognize artifacts written before this field existed. [Fingerprint normalization](../../packages/data-designer-config/src/data_designer/config/fingerprint.py#L195) · [Resume comparison](../../packages/data-designer-engine/src/data_designer/engine/dataset_builders/dataset_builder.py#L731)

Use the same loader and reader calls for default and conditional parameters.

| Selection | Injected loader call | Built-in loader’s call to the configured reader |
| --- | --- | --- |
| General Japanese | `loader(locale="ja_JP")` | `reader.get_dataset_uri("ja_JP")` |
| Japanese finance | `loader(locale="ja_JP", domain="finance")` | `reader.get_dataset_uri("ja_JP_finance")` |

Update the loader callable’s typing and document both identifiers on `PersonReader.get_dataset_uri`. Existing locale-only loaders continue to serve general recipes. If one is used with a domain selection, report that a domain-aware loader is required. Keep the original locale for value normalization and preserve the injected generator’s `generate_samples(size, evidence)` call. On first access to a missing local asset, report its path and pair-specific download command. Preserve the cause of failures from custom readers and query execution. [Reader hook](../../packages/data-designer-engine/src/data_designer/engine/resources/person_reader.py#L40) · [Query path](../../packages/data-designer-engine/src/data_designer/engine/resources/managed_dataset_generator.py#L42)

### 3. Expose and discover finance fields

Reuse the common person fields. Record the finance-specific default and opt-in additions and the filterable source columns in the finance entry. Use that selection in DuckDB projection and in final person-record assembly. Keep optional fields that are absent or entirely null in the sampled batch out of the result. Validate `select_field_values` from the metadata even when conditional sampler setup runs before a reader exists. A finance-only filter on a general person should identify the unsupported field and pair. A finance recipe can filter on an opt-in field while omitting it from its output. [Conditional setup](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/column.py#L79) · [Filter validation](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/data_sources/sources.py#L161) · [Projection](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/people_gen.py#L133) · [Final assembly](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/entities/person.py#L122)

Have `agent state persona-datasets` and `agent context` report the domain and installation status for each pair. Let the person-schema helper accept the same optional domain and inspect the selected file using the sampler's field groups. Keep its existing locale-only invocation. [Agent inventory](../../packages/data-designer/src/data_designer/cli/utils/agent_introspection.py#L208) · [Schema helper](../../skills/data-designer/scripts/get_person_object_schema.py#L24)

### 4. Update the documentation in the implementation PR

- Update the Person Sampling guide’s CLI and direct NGC instructions. Show how to download general Japanese and Japanese finance, including the direct NGC resource name and the two installed filenames. The current manual copy command matches only general resource directories. Add `domain` to the configuration table and a runnable recipe that filters on `personal_income`, reads `household_financial_assets` and shows when `financial_concerns_persona` is returned. [Person Sampling guide](../../fern/versions/latest/pages/concepts/person_sampling.mdx)
- Add the finance download example to `data-designer download personas --help`. Document `domain` on `PersonSamplerParams`, including that omitting it selects the general dataset. [CLI command](../../packages/data-designer/src/data_designer/cli/commands/download.py) · [Sampler parameter reference](../../packages/data-designer-config/src/data_designer/config/sampler_params.py)
- Update the dataset-building skill’s person-sampling reference with the domain-aware schema inspection command so recipe authors can see the fields available in the selected file. [Skill reference](../../skills/data-designer/references/person-sampling.md)
- Document dataset selection and the loader/reader contract in the sampling architecture guide. Update the agent introspection guide with a general and finance row, showing the domain, download estimate and independent installation status in `agent state persona-datasets` and `agent context`. [Sampling architecture](../../architecture/sampling.md) · [Agent introspection architecture](../../architecture/agent-introspection.md)

## Implementation status

The implementation uses the catalog's filename stem throughout installation, sampling and discovery. Local Parquet fixtures cover both install orders and a recipe that samples general and finance Japanese people together. The finance example in the Person Sampling guide also runs against a local fixture. The release checklist below tracks verification against the publisher's first renamed file. [Reviewed plan PR](https://github.com/NVIDIA-NeMo/DataDesigner/pull/1213)

## NGC release coordination

Use this checklist to coordinate the filename change with the publisher. As of December 14, 2026, NGC listed finance version `1.0.0` with `ja_JP.parquet`. [Feature issue #1179](https://github.com/NVIDIA-NeMo/DataDesigner/issues/1179) · [Versioned NGC file list](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemotron-personas/resources/nemotron-personas-finance-dataset-ja_jp/files?version=1.0.0)

- [ ] When the publisher ships `ja_JP_finance.parquet`, record the first version containing it, its file-list URL and its published compressed download size here and in the implementation PR.
- [ ] Run the release smoke test with that exact finance version. Use `ngc registry resource download-version` with the full `nvidia/nemotron-personas/nemotron-personas-finance-dataset-ja_jp:<first-version>` reference, install the file as described in the direct NGC guide and run the published finance recipe. Record the version and result. The regular DataDesigner CLI continues to download the latest version.
- [ ] Coordinate with the NGC publisher so the finance card’s **How to use it** example specifies `PersonSamplerParams(locale="ja_JP", domain="finance")` when a DataDesigner release supports it. Record the supporting DataDesigner version and verify the published example selects a finance field. [NGC finance card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemotron-personas/resources/nemotron-personas-finance-dataset-ja_jp)

## Acceptance checks

- Use fixture NGC bundles containing `ja_JP.parquet` (general) and `ja_JP_finance.parquet` (finance), plus a general-only auxiliary file. Test both install orders under an overridden managed-assets root. After each install, check the flat paths, contents, agent inventory and schema discovery. Refresh each pair and verify the other file is intact.
- Exercise a finance refresh from an old bundle containing only `ja_JP.parquet`, and a general bundle containing an auxiliary file named `ja_JP_finance.parquet`. Both cases should fail before modifying either installation.
- Run one recipe against small, distinguishable Japanese Parquet fixtures. Use the income filter from the example, read `household_financial_assets` from the resulting finance person and check that `financial_concerns_persona` follows the narrative flag. Verify source rows, `locale == "ja_JP"` and sex-label normalization for both columns.
- Exercise the finance selection in conditional parameters and with narrative output on and off. Cover a filter on an omitted narrative, validation before download, an unsupported pair and a missing local finance file.
- Give the fixture releases distinct download sizes. Check the plain listing’s domain hint and compare the finance estimate in the domain listing, dry run and agent inventory.
- Assert the exact general and finance loader keywords and one-argument reader calls in the table above, including a conditional finance branch. Load a serialized locale-only recipe with an existing custom loader and a generator implementing the original two-argument sampling interface.

### Resume regression fixture

Capture the following serialized recipe and its **pre-change** version 2 fingerprint as a literal test fixture. [Fingerprint tests](../../packages/data-designer-config/tests/config/test_fingerprint.py)

```yaml
columns:
  - name: population
    column_type: sampler
    sampler_type: category
    params: {values: [local, visitor]}
  - name: person
    column_type: sampler
    sampler_type: person
    params: {locale: ja_JP}
    conditional_params:
      'population == "visitor"': {locale: ja_JP, sex: Female}
```

The expected hash is `sha256:b67eb094d6e2b7adb5638d81af3dc16fea43c009379d312fe64997443139c0cb`. Assert that the legacy recipe and variants with explicit `domain: null` in either or both person parameter blocks retain that hash and version. Set `domain: finance` in each block separately and verify that each changes the fingerprint. Use stored pre-upgrade metadata in resume tests for both `ALWAYS` and `IF_POSSIBLE`.

Keep the automated tests on local fixtures. Additional domains can supply their own resource and field metadata. A full schema registry for historical datasets is tracked separately. [Schema proposal #573](https://github.com/NVIDIA-NeMo/DataDesigner/issues/573)
