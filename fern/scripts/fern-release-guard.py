# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject stale or unverified releases before changing the default documentation."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys


def main(argv: list[str] | None = None) -> int:
    """Require the requested release to remain GitHub's current verified stable release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-tag", required=True)
    args = parser.parse_args(argv)
    repository = os.environ.get("GITHUB_REPOSITORY", "NVIDIA-NeMo/DataDesigner")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository):
        print("::error::Invalid documentation repository.", file=sys.stderr)
        return 1
    try:
        latest = json.loads(
            subprocess.check_output(
                ["gh", "api", f"repos/{repository}/releases/latest"],
                stderr=subprocess.PIPE,
            )
        )
        body = latest.get("body")
        if body is None:
            body = ""
        if not isinstance(body, str):
            raise ValueError("Invalid release notes")
        if (
            latest.get("tag_name") != args.release_tag
            or latest.get("draft") is not False
            or latest.get("prerelease") is not False
            or "<!-- kitmaker-publication-pending -->" in body
            or (
                "<!-- data-designer-publisher: kitmaker -->" in body
                and "<!-- kitmaker-publication-verified -->" not in body
            )
        ):
            print(
                "::error::Docs publication requires the current verified stable release; this run is stale or unverified.",
                file=sys.stderr,
            )
            return 1
    except (OSError, ValueError, TypeError, AttributeError, subprocess.CalledProcessError):
        print("::error::Cannot confirm the current verified release; documentation was not changed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
