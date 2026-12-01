# ZIP/area-code lookup provenance

This directory rebuilds the bundled `zip_area_code_map.parquet` used by the US
person and phone samplers. It contains 33,772 Census ZIP Code Tabulation Areas
(ZCTAs), including Puerto Rico. ZCTAs approximate postal ZIP areas. Each row has
`zipcode` (five-character string), `count` (float64 population estimate), and
`area_codes` (a sorted, unique list of int64 candidates). The existing int64
`area_code` column remains as a deterministic representative for older readers;
the sampler uses `area_codes`.

## Sources and permissions

`sources.json` records exact download URLs, retrieval dates, and SHA-256 hashes
of the downloaded and checked-in inputs. It also records evidence for each
area code and jurisdiction in the bundled lookup.

| Source | Fields used | Published terms and reuse |
| --- | --- | --- |
| U.S. Census Bureau, 2023 ACS five-year table B01003 | ZCTA identifiers and population estimates | U.S. government work, public domain in the United States; may be reproduced. Source acknowledgment is provided below. |
| U.S. Census Bureau, 2023 national ZCTA Gazetteer | ZCTA representative coordinates | Same Census public-domain status. |
| U.S. Census Bureau, 2023 TIGER/Line state boundaries | State/territory containing each representative point | Bundled metadata states that the products are not copyrighted and are free to use in products/publications with Census acknowledgment. |
| Wikidata structured statements, two pinned query results | Item identifiers, coordinates, dialing codes (P473), postal codes (P281) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/): public-domain dedication with fallback permission to copy, modify, and redistribute, including commercially, without attribution or share-alike requirements. |
| State and federal records | In-service geographic area codes for the 50 states, DC, and Puerto Rico | The manifest cites independently recorded facts about individual assignments. It includes no source maps, text, or data files. [U.S. Copyright Office](https://www.copyright.gov/help/faq/faq-protect.html) |

The Census Bureau's [2023 TIGER/Line technical documentation, sections 1.1-1.2](https://www2.census.gov/geo/pdfs/maps-data/data/tiger/tgrshp2023/TGRSHP2023_TechDoc.pdf)
explains government-work copyright status, source citation, and trademark limits.
[Wikidata's licensing policy](https://www.wikidata.org/wiki/Wikidata:Licensing)
applies CC0 to structured data. Wikipedia articles and Wikidata project-page text
are not used. These data permissions impose no noncommercial or share-alike
restriction on the generated lookup. The repository's Apache-2.0 license covers
the rebuild code; it does not replace the source-data terms.

## Transformation

1. Keep ACS ZCTA population rows and join Gazetteer representative coordinates.
2. Assign states using the full Census state polygons. A reader for the pinned
   Polygon/DBF format and a NumPy point-in-polygon calculation handle multipart
   polygons, holes, and boundaries without additional geometry packages. Normalize
   Wikidata three-digit dialing codes and coordinates.
3. Check each normalized area code against the manifest's documented
   assignments. A locality can donate its code only when the code is listed as
   in-service and geographic and its jurisdiction matches the Census point.
4. Prefer literal five-digit Wikidata postal-code associations when the locality
   lies in the same state and within 50 km of the ZCTA point. Postal-code ranges
   and wildcards are not expanded.
5. Select the closest qualifying literal-postcode locality point, or otherwise
   the nearest same-state locality point by spherical distance. Retain codes from
   all accepted same-state localities at that point, including those without a
   literal postcode statement.
   Ties between points use the existing deterministic ordering; code alternatives
   at the chosen point are deduplicated, not discarded.
6. Write one row per ZCTA with its candidate list and unchanged population weight.
   The representative `area_code` still follows the previous ordering.
7. At runtime, sample a ZIP with its Census population weight, then choose uniformly
   among its candidates. An exact-ZIP request skips the ZIP draw. Having more
   candidates does not increase a ZIP's probability of being sampled.

The checked-in build has 18,749 explicit postal-code associations and 15,023
nearest-locality fallbacks. All ZIP identifiers and population weights match the
previous build. Candidate lists change for 213 ZIPs (0.63%) and representative
codes change for 152 ZIPs. The rebuild retains every previously selected
candidate that passes validation for its ZIP's state. Candidate lists contain
37,239 ZIP/code associations, and 2,322 ZIPs have more than one candidate.

This is a regional approximation for synthetic data, not a telephone service-area
or address lookup. A city's candidate list can contain both overlays and geographic
splits. Candidates are plausible at the chosen locality point, not verified for
each postal address or exact ZIP boundary. Uniform candidate selection does not
estimate actual telephone market shares. There are 348 fallback ZIPs
more than 50 km from their donor locality; the largest distance is about 231 km.
Population estimates and numbering statements reflect the pinned source dates.

The validation list covers the 333 geographic assignments used by the bundled
lookup. It is scoped to the lookup rather than an inventory of all in-service
codes. The reconciliation counts 386 distinct three-digit source values. Codes
outside the manifest are unverified for this build. The validation-source
change preserves all 37,239 ZIP/candidate associations, the 33,772 ZIP
identifiers, representative codes, and population weights from the previous
revision of the validation build.

The [libphonenumber prototype](https://github.com/NVIDIA-NeMo/DataDesigner/issues/1140#issuecomment-6696044052)
identified invalid candidates but did not cover five in-service overlays (436,
621, 624, 837, and 861). The manifest documents those assignments alongside the
other bundled codes.

## Future data improvements

Expanding missing overlay coverage needs an overlay-partner reference with
documented reuse terms and tests that preserve geographic splits. Further work
also includes refining ZIP-level boundaries and estimating candidate usage
proportions.

## Rebuild

From the repository root, using the development tools required by the project:

```sh
make install-dev
.venv/bin/python scripts/person_data/rebuild.py
cp .cache/person_data/report/build_report.json scripts/person_data/build_report.json
cp .cache/person_data/report/area_code_reconciliation.csv scripts/person_data/area_code_reconciliation.csv
.venv/bin/pytest -q scripts/person_data/test_rebuild.py
```

The rebuild uses the Python standard library and the project's existing NumPy,
pandas, SciPy, and PyArrow dependencies. It requires no additional build or runtime
packages, native geometry libraries, or downloaded extensions. The state reader
supports the pinned Census Polygon/DBF layout described by the published
[shapefile specification](https://www.esri.com/content/dam/esrisites/sitecore-archive/Files/Pdfs/library/whitepapers/pdfs/shapefile.pdf).
Unsupported layouts are rejected. Rebuild unit tests run with the engine suite
through both `make test-engine` and CI.

The script verifies every downloaded or checked-in snapshot hash before building.
It downloads the three pinned Census inputs into `.cache/person_data` on the
first run. The two compressed Wikidata snapshots are checked in because live
query results change. The numbering assignments are part of the manifest.
After populating the cache, `--offline` rebuilds without network access.

The default output replaces the packaged parquet. For a comparison build:

```sh
.venv/bin/python scripts/person_data/rebuild.py --offline \
  --output .cache/person_data/rebuilt.parquet \
  --report-dir .cache/person_data/report
```

The report directory contains `build_report.json`, `area_code_reconciliation.csv`,
and compressed per-candidate lineage (`mapping_provenance.csv.gz`): ZIP, code,
Wikidata item, method, state, and distance. The reconciliation lists each source
code's input/locality counts, rejection counts, candidate ZIP count, expected
population weight, and status. `unverified_numbering` indicates a code
absent from this build’s numbering manifest. `unverified_state` indicates a locality outside the
confirmed state or territory. Both counts also appear for rejected localities of
otherwise valid codes. Other statuses are `selected`, `no_retained_locality`,
`outside_zcta_states`, and `not_selected`.
Each ZIP's weight is divided equally between its candidates for this report.
Those expected weights describe the sampler, not measured telephone usage.
The build rejects any output code absent from the pinned input.

The checked-in report and reconciliation record the committed build. Standard
engine tests compare the packaged parquet to its recorded output hash and verify
the per-code counts and conserved population weights. Parquet byte
hashes can vary with writer versions; compare decoded tables across environments.
The recorded build used Python 3.12, NumPy 2.4.3, pandas 3.0.5, SciPy 1.17.1,
and PyArrow 24.0.0.

The parquet's `data_designer.provenance` key-value metadata embeds the complete
source manifest (URLs, hashes, and permissions), the manifest SHA-256, the rebuild
script SHA-256, and the ZIP/candidate sampling policy. The packaged NOTICE links
to the immutable Wikidata snapshots and the numbering facts reuse basis. Refresh the Wikidata link
and `SOURCE_REVISION_URL` when adopting new committed Wikidata snapshots.

To update sources, rerun the two `.sparql` queries, replace their compressed
snapshots and hashes, and update the Census URLs/hashes if changing vintage.
For a new area code, record each jurisdiction and cite evidence of in-service
geographic use, such as a regulator order and effective date. Rebuild, inspect
lineage and coverage, and update the build report and data notice.

## Source acknowledgment

Population and geography: U.S. Census Bureau, 2023 ACS five-year estimates,
2023 Gazetteer Files, and 2023 TIGER/Line state shapefiles. This product uses
Census Bureau data but is not endorsed or certified by the Census Bureau.
TIGER/Line is a registered trademark of the U.S. Census Bureau. Census boundaries
are statistical representations, not legal land descriptions.

Locality and dialing-code statements: Wikidata contributors, structured-data
query snapshots retrieved 2026-11-06, CC0 1.0.

Numbering validation: state and federal records and local public institution
notices. The source manifest attributes each geographic assignment.
