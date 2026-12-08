# Plan: Add an opt-in Kitmaker release path

Keep the existing publisher available while Kitmaker is deployed and verified.
Kitmaker publishes the four packages using public GitHub release assets and the
`KITMAKER_API_TOKEN` environment secret. It does not require Artifactory or Vault.

## Rollout and fallback

The existing commands retain their behavior:

```bash
make publish VERSION=X.Y.Z DRY_RUN=1
make publish VERSION=X.Y.Z TEST_PYPI=1
make publish VERSION=X.Y.Z
```

`scripts/publish.sh` and its existing flags remain available. Unmarked GitHub
releases retain the existing docs, tutorial packaging and health-check triggers.
Merging this PR does not route existing releases through Kitmaker automatically.
Keep the existing PyPI credentials authorized throughout the trial; retaining
code alone does not restore credentials revoked during an ownership transfer.

Use separate, clearly named `kitmaker-*` commands to opt into the new path.
Deploy the workflows to main, configure the environment, prepare a fresh RC,
review and publish its GitHub draft, and verify both indexes and installation.
Exercise a normal retry and read-only validation before declaring the path ready.
Retire the existing publisher only in a later, explicit change after live
verification and agreement on the cutover.

Choose one publishing path for each version. A failure before any upload may
leave an existing GitHub release/tag; use a fresh version with the existing
publisher instead of moving that tag. After any partial upload, inspect both
indexes and recover only missing files. Running the old full-batch publisher
against the same partially published version is not an automatic rollback.
Deleting a GitHub release does not undo files already published to PyPI.

## Opt-in release flow

```bash
make kitmaker-release VERSION=1.2.3rc1 SOURCE_REF=feature/my-release
```

This dispatches **Kitmaker release (opt-in)** on main with `mode=prepare`.
Preparation runs on standard GitHub-hosted runners. It adopts an existing UI
draft or creates one with generated notes, freezes the source commit, and checks
the GitHub environment and any previously sealed manifest before the build.
It tests and builds the four wheels and source archives, rebuilds the archives,
and installs the wheels together with the Slurm extra. It attaches the eight
original artifacts and their manifest to the draft. A protected job seals the
manifest digest using `KITMAKER_STATE_SECRET`. Keep **Set as a pre-release**
enabled even for a stable package version until publication is verified.

Preparation preserves human notes and adds this routing marker when it adopts
an existing draft, alongside freezing its source, before the preflight or build.
New drafts include the marker and prerelease status from creation, before any asset uploads. Publishing
during preparation therefore keeps the release on the Kitmaker path:

```html
<!-- data-designer-publisher: kitmaker -->
```

A maintainer reviews the notes, keeps **Set as a pre-release** checked, and clicks
**Publish release**. That is the only
production approval. A small `release-request.yml` workflow records the tag and
its source revision without checking out code or using credentials. Only marked
releases request Kitmaker publication. Its completion starts `release.yml` on
main through `workflow_run`; ordinary releases are ignored by that pipeline.

The main workflow authenticates the request's repository, workflow path, event,
conclusion, tag and source SHA, and checks the initiating maintainer's current
Maintain/Admin role. Reruns also check the rerunning user's role. Source builds
and installation tests receive read-only permissions and neither release secret.
Once the draft is public, the protected workflow uses the Kitmaker runner and
`KITMAKER_API_TOKEN` to discover the four projects and verify access. If the
runner is unavailable, the job queues until a matching runner becomes available.
If the access check fails, the GitHub release stays provisional. Fix access,
then retry the same version with `make kitmaker-retry VERSION=X.Y.Z`.

Kitmaker first runs static checks on the artifacts at the public URLs for all
four packages. Once those dry runs pass, the workflow publishes config, engine,
base, and Slurm in order, waiting for each publication to finish. Kitmaker
resolves public dependencies during stable publication, so the matching base
version must be available when Slurm is published.
Verify every filename and checksum on PyPI.org and NVIDIA's
index, then clean-install `data-designer[slurm]`. Only then remove the pending
notice, add a verification marker, clear GitHub prerelease status for stable package
versions, promote eligible releases to Latest, and dispatch follow-up automation.
Marked releases skip the original release-event follow-ups until this verification
succeeds; ordinary releases keep their existing behavior.

Completion jobs queue across tags. Numeric stable/post-version comparison keeps
an older completion from replacing a newer Latest or default docs. Tutorial
packaging and health checks check out the exact verified commit SHA; the tag only
identifies the release receiving assets. Fern rechecks the current verified stable
release immediately before snapshot/branch updates and publication, under its
shared publication lock, so a delayed or rerun older job cannot replace `/latest`.

Saving a draft alone does not trigger Actions. To start directly in the GitHub
UI, create a draft with the marker, a new `vX.Y.Z` tag, source branch and reviewed
notes, and enable **Set as a pre-release**, including for stable versions. Then
publish it. The workflow builds and stages the artifacts automatically. If a new
Kitmaker release was mistakenly published as stable, source resolution marks it
provisional before environment or Portal preflight; failed verification leaves it
as a prerelease rather than Latest.
A tag need not exist before human publication. Stable releases must come from
main history; feature branches may release RCs/prereleases while retaining the
release workflows inherited from main. Tags and staged bytes are never replaced.

## Release-content trust boundary

This GitHub-asset publishing path trusts repository Write users for release
content. They can edit release assets; Maintainers/Admins alone authorize this
pipeline's publication, retries and recovery. The build seal authenticates the
original build during client validation. GitHub download URLs remain mutable,
and Kitmaker does not accept an expected checksum to pin its later fetch.
There is therefore a replacement window after the client check. Keeping this
path accepts that repository Write users are trusted during that window; it does
not provide isolation from malicious release-asset writers or immutable staging.

## GitHub environment setup

Merge the workflows into protected main before use. Give the maintainers team
Maintain access and protect `v*` tags against updates/deletions. Keep GitHub
releases mutable for recovery records and tutorial assets.

Under repository **Settings > Environments > kitmaker**:

1. Set deployment branches/tags to **Selected branches and tags** and add only
   the **main branch**. Allow no tags or other branches. This restriction keeps
   feature/tag workflow code from obtaining the token; RC source is built in a
   separate read-only job while the publisher runs on main.
2. Remove required reviewers and wait timers. Human publication of the reviewed
   draft is the approval. The workflow rejects additional gates or broader
   environment access before scheduling secret-bearing jobs.
3. For draft preparation, set **KITMAKER_STATE_SECRET** to a dedicated,
   high-entropy random value. If the environment already has a dedicated state
   key, keep its current value. Protected jobs on main use it to authenticate
   build seals and encrypt recovery records. Retain it across Portal token
   rotations so earlier releases remain verifiable.
4. For publication, add **KITMAKER_API_TOKEN** containing the shared Portal
   service-account token. Keep this credential separate from the state key.
5. After the draft is published, the workflow discovers all four project IDs and
   their human owner email from Portal using the stored token. No KITMAKER_CONFIG_JSON
   variable or manually entered owner/project IDs are needed. Discovery requires
   exactly one accessible production project for each canonical package name,
   distinct positive IDs, matching project details and one shared human owner
   with an NVIDIA email. Missing or ambiguous projects, test projects and invalid
   ownership stop the job before a release submission. The derived configuration
   contains no token, lives only in a temporary file, and is cleaned up afterward.
6. Give the repository access to a runner that can reach Portal. If its label
   differs from `linux-amd64-cpu4`, set the repository Actions variable
   **KITMAKER_RUNNER** to that label. The runner needs Python 3.11+, uv/gh/curl,
   NVIDIA CA trust and Portal connectivity for post-publication operations.

**Migrating existing releases.** Older releases may have used the Portal token
as their state key. The Kitmaker runner can still read those seals and receipts
with the original token. Before rotating that token, or replacing an old token
stored in `KITMAKER_STATE_SECRET`, preserve the original value as the optional
`KITMAKER_LEGACY_STATE_SECRET` environment secret. Only post-publication jobs
receive this historical key, solely to decrypt existing records. New
installations need only the dedicated state key and the current Portal token.
For a draft already sealed with an old token, review and publish the original
draft so the Kitmaker runner verifies its seal. Hosted draft retries use the
dedicated state key.

If an older preparation run is still queued for its first Kitmaker preflight,
cancel that run after this workflow reaches main and dispatch a fresh
`make kitmaker-release` for the same draft. Rerunning the old attempt keeps
its original workflow revision.

## Optional TestPyPI rehearsal

```bash
make kitmaker-release VERSION=1.2.3rc1 SOURCE_REF=feature/my-release TEST_PYPI=1
```

Kitmaker has no TestPyPI upload target. This explicit preparation option uses
PyPA's action with separate TestPyPI Trusted Publishers and GitHub OIDC. Configure
each of the four projects for NVIDIA-NeMo/DataDesigner, workflow `release.yml`,
environment `test-pypi`. Restrict that environment to main without reviewers or
wait timers. This rehearsal does not publish to production or publish the draft.

The TestPyPI rehearsal runs entirely on GitHub-hosted runners during draft
preparation. The upload waits for staging and sealing. It checks the saved manifest
digest and copies only the eight distributions whose hashes match the sealed manifest.
Verification checks every TestPyPI file/hash and installs the exact four wheel
URLs with `[slurm]`; other dependencies resolve from production PyPI. Existing
TestPyPI files may be skipped, but their checksums must match. Upload and
installation checks run in separate jobs. A successful TestPyPI rehearsal proves
packaging and installation, not production publishing rights.

## Kitmaker retry and recovery

```bash
make kitmaker-retry VERSION=1.2.3rc1
make kitmaker-retry VERSION=1.2.3rc1 DRY_RUN=1
make kitmaker-retry VERSION=1.2.3rc1 DRY_RUN=1 VALIDATION_ATTEMPT=2
make kitmaker-retry VERSION=1.2.3rc1 ARTIFACT=exact-missing-filename.whl
make kitmaker-retry VERSION=1.2.3rc1 ARTIFACT=exact-missing-filename.whl PUBLICATION_ATTEMPT=2
make kitmaker-recover VERSION=1.2.3rc1 RECEIPT=data-designer-config-publish.json
```

After human publication, validation, publication retries and UUID recovery use
the Kitmaker runner. Retries reuse the original assets and accepted UUIDs.
`DRY_RUN=1` verifies those bytes and runs Portal validation without changing
release notes or Latest.
Retries of already verified releases verify the original assets without changing
stable/prerelease status, notes or Latest, even if the retry is cancelled or fails.
Missing or changed original files are rejected rather than repaired or replaced.
A new validation attempt requires earlier requests to be terminal. A new
publication attempt is restricted to a terminal failed single-file attempt,
all earlier project uploads terminal, and that filename absent on both indexes.
Unknown outcomes, active jobs, transport failures or an already-present file
block a new upload. Never delete submission evidence to force a retry.

The protected build-seal job authenticates the original manifest digest together
with its repository, tag and source commit. It uses the existing state encryption
key, without giving the source build a publishing credential. Preflight verifies
the saved manifest digest against the seal before the build can use restored
artifacts. Validation, publication and UUID recovery also require the seal. Only
the original Actions build can create a seal, using its own manifest digest. If sealing was
interrupted, rerun that job in the original Actions run; a new retry must not
approve a replacement manifest from mutable release assets.

Append-only records authenticate the exact attempt prefix and request digest;
UUIDs and intents are encrypted. Copying evidence under another attempt filename
cannot authorize resubmission. An uncertain POST with no saved UUID blocks
retry. `kitmaker-recover` uses the stored environment token to identify a unique
original request in authenticated Portal history after its recorded intent,
checks the complete payload, then saves the encrypted UUID without another POST.
Supply the same ARTIFACT and attempt values as the interrupted run, then resume
with `kitmaker-retry`. Missing or ambiguous history fails closed. A local
`record-uuid --uuid` command remains available for a manually confirmed original
request. UUIDs and tokens are never public workflow inputs.

Advanced local commands are `kitmaker-prepare`, `kitmaker-portal` and
`kitmaker-status`. Local submissions use KITMAKER_API_TOKEN, the four-project
config and an immutable artifact base URL. The example configuration remains
available for advanced local use; GitHub Actions discovers these values itself.
These local commands do not replace the existing `scripts/publish.sh` path.


### Confirming absence before a retry

A new single-file publication attempt requires confirmed absence on both indexes.
HTTP 404 confirms absence. HTTP 200 must contain valid PyPI metadata for the exact
package/version or a complete NVIDIA listing of hashed distributions for that
package. Maintenance/login pages, empty or truncated listings, mismatched metadata,
and malformed file links stop the retry without submitting another upload.
