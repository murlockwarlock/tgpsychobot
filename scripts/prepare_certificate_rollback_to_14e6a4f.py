#!/usr/bin/env python3
"""Auxiliary fail-closed SQL preflight/backfill for an exceptional rollback to 14e6a4f.

NOTE: The primary and only universally safe emergency rollback mechanism is setting
``POST_ISSUANCE_CONTINUATION_ENABLED=false`` while keeping the new runtime (preserves
``v2:`` deduplication, snapshots, ``system_event``, and deferred ``<DATA>``).
Direct rollback to ``14e6a4f`` is NOT universally safe, and SQL shadow backfill alone
does not prove runtime compatibility of ``14e6a4f`` against post-release data.
Do NOT run this script against production without an explicit maintenance rollback plan.

Usage:
  DATABASE_URL=... BOT_TOKEN=... python3 scripts/prepare_certificate_rollback_to_14e6a4f.py
  DATABASE_URL=... BOT_TOKEN=... python3 scripts/prepare_certificate_rollback_to_14e6a4f.py --apply

Exit code 0 means preflight found no listed blockers for SQL shadow projection (with
active ``certificate_followup_configs`` kept enabled). Exit code 1 means direct rollback
to ``14e6a4f`` would lose deduplication or in-flight data — use
``POST_ISSUANCE_CONTINUATION_ENABLED=false`` instead.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


async def _main(apply: bool) -> int:
    from certificate_followup_service import prepare_rollback_to_legacy_runtime
    import database

    try:
        report = await prepare_rollback_to_legacy_runtime(database.async_session_maker, apply=apply)
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        return 0 if report.safe_for_14e6a4f else 1
    finally:
        await database.engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Insert idempotent legacy 32-hex shadow receipts and finalize recorded cert_sent v2 rows.",
    )
    args = parser.parse_args()
    return asyncio.run(_main(apply=args.apply))


if __name__ == "__main__":
    raise SystemExit(main())
