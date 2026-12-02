# Plan: Publish DataDesigner through Kitmaker

Related onboarding ticket: [KITMAKER-5263](https://nvidia.atlassian.net/browse/KITMAKER-5263).

Build the four packages, attach their eight wheel/source files to a GitHub
release, and submit those public asset URLs to Kitmaker. Artifactory is
unnecessary. Publishing the reviewed GitHub draft is the only production human
gate. Automatic validation and publication follow that click.

## Release flow

1. In GitHub, create a draft with a new `vX.Y.Z` tag, select its source branch,
   and write the release notes. The tag does not need to exist beforehand.
2. Click **Publish release**. The `release.published` event starts the pipeline.
   Stable releases must be on main's history. Feature branches may release
   RCs/prereleases and must retain the release workflows inherited from main.
3. Trusted automation authorizes the initiating user's Maintain/Admin repository
   role and resolves the tag's exact commit. The source checkout receives no
   GitHub write credential or Portal token. All four package test suites run;
   all four wheels and source archives are checked, including rebuilding the
   sdists and installing the local wheels with the Slurm extra.
4. Attach the tested artifacts and manifest to the now-public release, preserving
   human notes and adding a publication-pending notice. Kitmaker fetches those
   public URLs, validates them, then publishes automatically to PyPI.org and
   pypi.nvidia.com. Publish config, engine, base, then Slurm: Slurm requires the
   matching base version during stable-release dependency resolution. There is no
   second environment approval.
5. Verify all eight filenames and checksums on both indexes, then install
   `data-designer[slurm]` from PyPI outside the checkout. Only after success does
   automation remove the pending notice, set latest/prerelease status, and
   dispatch docs, tutorial packaging and health checks for that exact tag.

Installation checks execute release-package code in read-only jobs with no
publishing or OIDC permissions. The separate promotion job rechecks the exact
index files before editing the release and dispatching follow-up workflows.
TestPyPI publication and its installation check use the same separation.
Completion jobs queue across tags. Only the highest published stable version can pass verification and be
promoted to latest and dispatched to default docs; finishing or retrying an older
version preserves the newer latest release. Numeric ordering includes post releases.

Saving or editing a draft does not trigger GitHub Actions. To build before the
human publication gate, explicitly run **Release Python packages** with
`mode=prepare`, or use:

```bash
make release VERSION=1.2.3rc1 SOURCE_REF=feature/my-release
# make publish VERSION=... is an alias for draft preparation.
```

Before building, preparation runs a read-only Portal preflight through the same
protected-main reusable workflow, Vault OIDC role, environment and runner used
for publication. It authenticates the shared token and verifies access, names,
IDs and human ownership for all four projects. This catches runner, Vault and
project configuration failures without making a Portal submission.

Preparation adopts an existing UI draft or creates one with generated notes.
It attaches the binaries, freezes the draft target to the tested commit, and
leaves the draft unpublished. Human notes are preserved. Tag pushes alone do
not start this workflow. When the human publishes the GitHub release, the
next run restores the original artifact bytes rather than rebuilding different
archives; tests and package installation checks still run.

Existing drafts are pinned to the resolved commit before the build starts;
already-prepared drafts cannot be retargeted to another commit under the same
version. Staging and promotion refresh release notes immediately before editing
them so notes changed during a build or validation are preserved.

Draft restoration runs in the trusted main job with write access, which GitHub
requires to see drafts. An Actions artifact carries those original files into
the read-only source build job. The original manifest digest remains bound to
the later staging and Kitmaker jobs.

## Optional TestPyPI rehearsal

```bash
make release VERSION=1.2.3rc1 SOURCE_REF=feature/my-release TEST_PYPI=1
# Also supported: make publish VERSION=1.2.3rc1 TEST_PYPI=1
```

This opt-in preparation run uploads the same eight distributions to TestPyPI
using PyPA's publishing action and GitHub OIDC. Production Kitmaker jobs remain
skipped. The GitHub draft remains unpublished. TestPyPI errors fail the overall
run even if its parallel draft asset upload succeeds; inspect the run before
publishing the draft. Verification checks every TestPyPI filename/hash and
installs all four exact TestPyPI wheel URLs with `[slurm]`; other dependencies
resolve from production PyPI. An extra index fallback cannot silently substitute
production copies of our packages. Existing TestPyPI files may be skipped on
retry, but their checksums must still match.

One-time setup is separate from production PyPI ownership:

- Create/access a TestPyPI account and all four matching project names. For new
  names, register pending Trusted Publishers; existing projects require owner
  access to configure their publishers.
- For each project, configure repository owner `NVIDIA-NeMo`, repository
  `DataDesigner`, workflow filename `release.yml`, environment `test-pypi`.
- Create GitHub environment `test-pypi`, restrict it to main, and leave reviewers
  and wait timers unset. The explicit manual opt-in authorizes this test upload.
- No Kitmaker token or long-lived TestPyPI API token is needed for this path.

Kitmaker's documented wheel API targets PyPI.org/NVIDIA's index and has no
TestPyPI destination; deprecated `publish_to` is ignored. TestPyPI is a separate
service with separate accounts/project permissions and may prune data. This
rehearses packaging and installation, not Kitmaker's production upload rights.

## Repository and Vault setup

Merge the workflows into protected main before use. Feature release branches
must incorporate those workflow files without editing them. Their trusted main
ancestor is checked so later main updates do not strand prepared releases.
Give the maintainers team **Maintain**
repository access; tokens are shared through automation rather than individuals.
Protect `v*` tags against updates/deletions. Keep releases mutable because
recovery markers and tutorial assets are attached after publication.

Configure the `kitmaker` environment without required reviewers or wait timers;
allow the release tags and main dispatches. Set `KITMAKER_RUNNER` to an authorized
NVIDIA runner with Python 3.11+, uv/gh/curl, trusted NVIDIA CAs and Portal/Vault
connectivity. The default runner label is `linux-amd64-cpu4`.

Set `KITMAKER_CONFIG_JSON` to the human Portal owner's NVIDIA email and the four
numeric project IDs. Configure `KITMAKER_VAULT_URL`, `KITMAKER_VAULT_ROLE`, and
`KITMAKER_VAULT_SECRET` (KV selector for the verified shared Portal token).
Optional namespace, JWT auth path and CA settings are documented in
`kitmaker.yml`. Bind the Vault role to the repository, environment and
`job_workflow_ref=NVIDIA-NeMo/DataDesigner/.github/workflows/kitmaker.yml@refs/heads/main`.
Privileged jobs call that reusable workflow on protected main, and check the
published release before retrieving the token for validation, publication or
recovery, including feature RCs. The read-only preflight also supports drafts.

## Recovery

```bash
make release-retry VERSION=1.2.3rc1
make release-retry VERSION=1.2.3rc1 DRY_RUN=1
make release-retry VERSION=1.2.3rc1 DRY_RUN=1 VALIDATION_ATTEMPT=2
make release-retry VERSION=1.2.3rc1 ARTIFACT=exact-missing-filename.whl
# If that single-file upload itself fails terminally and the file is still absent:
make release-retry VERSION=1.2.3rc1 ARTIFACT=exact-missing-filename.whl PUBLICATION_ATTEMPT=2
# For a lost submission response, recover the original UUID before resuming:
make release-recover VERSION=1.2.3rc1 RECEIPT=data-designer-config-publish.json
```

Publication is non-atomic. Check both indexes after a failure and retry only
files missing on both; never overwrite a tag, release file, or submission record.
`VALIDATION_ATTEMPT=2` permits fresh validation only after prior requests reach
terminal states. It cannot bypass an uncertain POST. `DRY_RUN=1` verifies the
original public artifacts and runs Portal validation without editing release notes,
latest status or publication metadata. `PUBLICATION_ATTEMPT=2` is restricted to
one exact artifact after all earlier project submissions are terminal, the previous
single-file attempt failed, and both indexes confirm the filename is absent.
Unknown outcomes, active jobs, HTTP/network failures and a file present on either
index block a new publication attempt. Keep the same attempt to resume normally.
Advanced local Portal commands remain available as `make publish-portal` and `make publish-status`.
Deleting a GitHub release does not undo an already-uploaded PyPI release.

Append-only GitHub records save submission intent before every Portal POST and
its UUID immediately afterward. They contain request digests, encrypted UUIDs
and states, never tokens, owner email, raw Portal responses or internal logs.
Evidence authenticates its exact attempt prefix as well as the request digest;
copying a rejection or UUID under another attempt filename cannot authorize a POST.
An uncertain POST with no saved UUID blocks resubmission. The maintainer-only
`release-recover` command uses the token in Vault to find a
unique matching original request created after the authenticated submission intent,
then saves its encrypted UUID. It performs no build, validation or publication POST;
resume with `release-retry` afterward. Supply the same `ARTIFACT`,
`VALIDATION_ATTEMPT` and `PUBLICATION_ATTEMPT` as the interrupted run. UUIDs are
never public workflow inputs and maintainers need not retrieve the shared token.
Ambiguous or missing history fails closed. For a manually confirmed original UUID,
the advanced local `record-uuid --uuid` command accepts it only after the Portal
project and all artifact URLs match the saved intent. Recovery also compares Portal's authenticated
original request (project release history) against the owner, artifact URLs,
publication mode and mirroring strategy, and refuses UUIDs already bound to a
different request. Fernet protects UUIDs because Portal status lookups
may be anonymous. The wrapping secret defaults to the Portal token; retain it
via `KITMAKER_VAULT_STATE_SECRET` when rotating tokens while releases still need
recovery.

An explicit 400/401/403/404/422 rejection is recorded separately, with authenticated
evidence that Portal did not accept that attempt. After correcting access or
inputs, rerun the command; a new intent records the next attempt without deleting
history. Transport failures, HTTP 408/409/429, and server errors remain uncertain
and cannot be replayed automatically. A rejected attempt never authorizes a
later attempt whose own outcome is unknown.

Before a new upload, both the local client and GitHub recovery check earlier
uploads for the same project across batch and single-file receipt names. An
unknown request or a batch with active jobs must be resolved first. Once any
single-file publication exists, do not return to a new full-batch upload; retry
the remaining missing filenames individually.

Retries restore original public artifacts, not rebuilds. If initial GitHub asset
staging was interrupted, recover the original `release-distributions` Actions
artifact from that run and attach the missing original files/manifest before
retrying. Do not attach a newly built archive under an existing filename.

## Validation and rollout

Focused tests cover the UI publication path, adoption of an existing draft,
maintainer roles, real Git feature-branch history, prepared asset reuse,
interrupted Kitmaker submissions, encrypted recovery, index integrity,
TestPyPI installation and Make/workflow contracts. Ruff and Actionlint check
the scripts and workflows. Earlier branch validation also ran all four package
suites and built eight real local distributions at unpublished `1.0.2rc99`,
rebuilt all four sdists and installed all local wheels outside the checkout.

Repository settings, Vault and TestPyPI Trusted Publishers still require
administrator configuration. The first external exercise should be an RC,
optionally rehearsed on TestPyPI, then published through the single human gate.
No live upload or external settings change is performed during development.

Sources: [Kitmaker wheel API](https://kitmaker.gitlab-master-pages.nvidia.com/kitmaker-docs/users/portal-api/wheel-release-api.html),
[GitHub release events](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#release),
[TestPyPI accounts](https://packaging.python.org/en/latest/guides/using-testpypi/),
[TestPyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
