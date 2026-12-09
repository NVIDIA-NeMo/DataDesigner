---
date: 2026-12-09
issue: 1179
status: proposal
---

# Plan: Domain-specific persona datasets

A recipe should be able to sample one person from the Japanese finance dataset and another from the general Japanese dataset. Both use Japanese locale conventions, but the finance dataset also describes household assets and financial concerns. Extend the existing `PERSON` sampler and `download personas` command with an optional `domain`. Start with Japanese finance. [Issue #1179](https://github.com/NVIDIA-NeMo/DataDesigner/issues/1179)

## Proposed interface

```sh
data-designer download personas --locale ja_JP
data-designer download personas --locale ja_JP --domain finance
```

```python
general = dd.PersonSamplerParams(locale="ja_JP")
finance = dd.PersonSamplerParams(locale="ja_JP", domain="finance")
```

| Selection | Proposed file under `managed-assets/datasets/` | Output |
| --- | --- | --- |
| `ja_JP`, domain omitted | `ja_JP.parquet` | Existing Japanese person fields |
| `ja_JP`, `finance` | `ja_JP_finance.parquet` | Person fields and the published structured finance attributes |

For the finance selection, `with_synthetic_personas=True` also returns the published narrative fields. The public dataset card gives `household_financial_assets` and `financial_concerns_persona` as examples of the two kinds of field. Verify their names and types in the managed NGC edition before committing to the output contract. [Japanese finance dataset card](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Finance-Japan)

## Implementation sequence

1. **Confirm the managed asset.** Obtain the NGC resource name, the packaged Parquet filename and the column schema from the publisher. Check that it provides usable `first_name`, `last_name` and `age`. Sampling applies an age filter by default, attaches the locale and uses the names to derive an email. The public edition omits names. If the managed edition also lacks a required input, settle the source mapping with the publisher before enabling the pair. [Required fields](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/entities/dataset_based_person_fields.py#L15) · [Derived fields](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/entities/person.py#L92)

2. **Resolve and install each published pair.** Put a small lookup in `data-designer-config` keyed by `(locale, domain)`. Reuse the existing locale metadata for general datasets. Give each entry an NGC resource, expected source filename and local dataset identifier. Have the CLI install the expected file at the resolved destination and check that same path for download status. Today it moves each Parquet by its source basename, so two releases named `ja_JP.parquet` can overwrite each other. A single `--domain` option lets listing, interactive selection, `--all` and `--dry-run` share the lookup. With a domain, offer its published locales. With the option omitted, keep the current general-locale behavior. Reject an unpublished pair before downloading. [Persona repository](../../packages/data-designer/src/data_designer/cli/repositories/persona_repository.py#L41) · [Download service](../../packages/data-designer/src/data_designer/cli/services/download_service.py#L99)

3. **Select the same asset when sampling.** Add `domain: str | None = None` to `PersonSamplerParams` and validate the pair against the lookup. Exclude `domain` from `generator_kwargs` so it never becomes a DuckDB filter. Include it in the generator cache key and resolve it for both ordinary and conditional parameters. Pass the dataset identifier to the one-argument `PersonReader.get_dataset_uri` hook. Existing general datasets still pass their locale. Carry the actual locale separately for Japanese sex-label normalization and the returned person record. For a published but missing file, identify the pair and its download command. [Sampler parameters](../../packages/data-designer-config/src/data_designer/config/sampler_params.py#L517) · [Generator loading](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/people_gen.py#L181) · [Reader and normalization](../../packages/data-designer-engine/src/data_designer/engine/resources/managed_dataset_generator.py#L42)

4. **Expose the agreed finance fields.** For `(ja_JP, finance)`, extend the default output fields with its structured attributes and the opt-in output fields with its narratives. Use the selected field lists for both Parquet projection and final record assembly so a field read from disk survives into the recipe. Validate finance-specific `select_field_values` against the selected dataset's filterable source fields. A valid filter may reference a field omitted from the output. A finance-only filter on a general Japanese person should name the unsupported field and selected dataset. Keep the existing calling convention for injected generators. [Filter validation](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/data_sources/sources.py#L161) · [Parquet projection](../../packages/data-designer-engine/src/data_designer/engine/sampling_gen/people_gen.py#L133) · [Projection PR #1190](https://github.com/NVIDIA-NeMo/DataDesigner/pull/1190)

## Trade-offs and delivery

Ship these changes together for the first confirmed pair. Using one CLI command keeps the existing download options available as domains are added. An explicit lookup accommodates NGC naming differences and records which locale/domain combinations exist. A full schema registry for every historical locale is a separate proposal. The first implementation needs only the field decisions for Japanese finance. [Schema proposal #573](https://github.com/NVIDIA-NeMo/DataDesigner/issues/573)

## Acceptance checks

- Mock two NGC resources that ship the same basename. Download both, repeat the finance install and verify each installed-status check and file content independently.
- Sample both Japanese datasets in one recipe using tiny local Parquet fixtures with distinguishable rows. Filter the finance column on one of its structured attributes and read that attribute from the result. Verify `locale == "ja_JP"` and Japanese value normalization for both.
- Exercise the finance selection through conditional parameters and with narrative output on and off. Include a filter on a supported field omitted from the output.
- Cover a previously serialized locale-only config, an existing custom reader, an unpublished pair and a missing finance file. Check that the latter two point to the appropriate remedy.

The implementation PR should record the confirmed NGC resource and schema and add a runnable Japanese finance example to the person sampling guide.
