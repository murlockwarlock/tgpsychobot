#!/usr/bin/env python3
"""Fail-closed preflight and legacy-shadow preparation before rolling back to 14e6a4f.

Usage:
  DATABASE_URL=... BOT_TOKEN=... python3 scripts/prepare_certificate_rollback_to_14e6a4f.py
  DATABASE_URL=... BOT_TOKEN=... python3 scripts/prepare_certificate_rollback_to_14e6a4f.py --apply

Exit code 0 means the database is safe to run under 14e6a4f (with active
``certificate_followup_configs`` kept enabled so 14e6a4f does not fall back to
receipt-less delivery). Exit code 1 means direct rollback to 14e6a4f would lose
deduplication or post-release data — use ``POST_ISSUANCE_CONTINUATION_ENABLED=false``
instead of reverting to 14e6a4f.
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
