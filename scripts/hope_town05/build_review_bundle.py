"""Backward-compatible entrypoint for the active HOPE review bundle.

The Town05 implementation is no longer the training source of truth. Keeping
this module as a delegate prevents the historical command from regenerating a
stale Town05-only document.
"""

from scripts.build_hope_original_tesla_review_bundle import build


if __name__ == "__main__":
    print(build())
