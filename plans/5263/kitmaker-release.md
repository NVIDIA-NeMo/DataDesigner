# Plan: Publish DataDesigner through Kitmaker

Related onboarding ticket: [KITMAKER-5263](https://nvidia.atlassian.net/browse/KITMAKER-5263).

The agreed approach follows UserSim: build the four distributions once, publish
their eight wheel/source files as public GitHub release assets, and submit those
URLs to Kitmaker. Artifactory is unnecessary. GitHub publication precedes PyPI
publication; documentation must wait for live package verification.

## Delivery

1. Retain the existing local preparation and Portal client commands.
2. Add a tag/manual release workflow with a release-team approval before public
   GitHub publication and a separate approval before Kitmaker publication.
3. Retrieve the shared Portal credential from Vault using GitHub OIDC on an
   NVIDIA runner. Repository settings provide the four project IDs and owner.
4. Persist credential-free, append-only submission markers on the GitHub release
   before every Portal POST, then save its UUID immediately. An interrupted POST
   with no saved UUID requires investigation, never automatic resubmission.
5. Verify exact artifacts on both indexes and install the public `[slurm]` extra
   before promoting the release and dispatching existing documentation jobs.
6. Test request construction, interrupted/repeated runs, release asset reuse,
   index verification, approval enforcement, and workflow dependencies locally.
   First external validation is an operator-approved RC after merging.

## Choices and boundaries

The workflow keeps releases mutable because existing notebook/tutorial jobs add
assets after publication. No artifact or tag is overwritten during recovery.
Only missing files are retried after a partial Kitmaker failure. Small public
coordination records contain request digests, encrypted UUIDs and states, never
tokens, owner email, Portal responses or internal logs. Fernet authenticates and
encrypts UUIDs because Portal status lookups may be anonymous. The wrapping
secret defaults to the Portal token; an optional stable Vault secret preserves
recovery across token rotations. Detailed receipts remain local.

Repository environments, team reviewers, tag rules, Vault roles/secret paths,
and NVIDIA runner access require administrator configuration. The branch does
not alter these external settings or publish anything during development.

## Implemented behavior

`release.yml` starts from a `v*` tag push, or a manual dispatch targeting an
existing tag on main's history. `make publish VERSION=X.Y.Z` dispatches the
protected publication workflow; `DRY_RUN=1` stops after Kitmaker validation but
still publishes approved GitHub assets. `make release VERSION=X.Y.Z` also
defaults to validation. Local Portal operations remain available as
`make publish-portal` and `make publish-status`.

All four package suites run before building. Exact source archives are rebuilt,
and local wheels are installed together with the Slurm extra. Runner access to
Portal is checked before GitHub publication. The tested manifest digest is
passed between workflow jobs so edited public metadata cannot replace the
tested artifact set. Slurm publication precedes the base package's extra.

The GitHub release initially has a publication-pending notice and prerelease
status. After both indexes expose the expected hashes and the public Slurm extra
installs, the workflow removes the notice and restores the version's intended
prerelease/latest status. It explicitly dispatches docs, tutorial packaging and
health checks for that exact tag; `GITHUB_TOKEN` release events do not trigger
those workflows. Existing manual and scheduled entry points remain available.

Submission intent and encrypted UUID records survive lost runners. An uncertain
POST cannot be replayed, including by increasing the validation attempt. The
`record-uuid` command accepts only an original UUID whose Portal project and
artifact URLs match the saved intent. `VALIDATION_ATTEMPT=2` permits a fresh
validation only after prior attempts terminate; production recovery selects an
exact missing filename through `ARTIFACT=...`.

## Validation

- All four package suites passed with `make test` after updating the Slurm
  release-order contract to read the new client.
- Focused release/recovery/workflow tests exercise interrupted submissions,
  changed inputs, encrypted records, explicit validation retries, approval
  configuration, manifest binding and post-publication verification.
- Repository formatting/lint checks and Actionlint pass.
- Eight real local distributions at the unpublished test version `1.0.2rc99`
  built successfully. Each exact sdist rebuilt with no version override, and
  all four local wheels installed and imported together outside the checkout.
- External GitHub/Portal publication and Vault OIDC require operator
  configuration and an approved first RC; no release was published in this work.
