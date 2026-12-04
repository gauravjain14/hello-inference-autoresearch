"""Operator commands for the knowledge base's shared store.

    python -m arc.kb chain                                   # is the chain whole? where does it break?
    python -m arc.kb recover --by <operator> --reason "..."  # append a recovery record after a break
    python -m arc.kb stranded [--home PATH ...]              # records other checkouts' own stores hold and this lacks
    python -m arc.kb adopt --by <operator> [--home PATH ...] # append them to the shared store (arc/kb/stranded.py)

The shared store is the canonical home's state/kb.jsonl (arc/canonical.py), whichever checkout runs this.
"""
from __future__ import annotations

import argparse
import json

from pathlib import Path

from arc.kb import stranded
from arc.kb.store import chain, recover


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("chain")
    r = sub.add_parser("recover")
    r.add_argument("--by", required=True)
    r.add_argument("--reason", required=True)
    s = sub.add_parser("stranded")
    s.add_argument("--home", action="append", default=[], help="another home to look in (repeatable)")
    d = sub.add_parser("adopt")
    d.add_argument("--by", required=True)
    d.add_argument("--home", action="append", default=[], help="another home to look in (repeatable)")
    a = ap.parse_args(argv)
    if a.command == "chain":
        st = chain()
        print(json.dumps({k: st[k] for k in ("ok", "lines", "bad_at", "why")} | {"records": len(st["records"]),
                                                                                 "recoveries": len(st["recoveries"])}))
    elif a.command == "recover":
        print(json.dumps(recover(a.by, a.reason)))
    elif a.command == "stranded":
        print(json.dumps(stranded.stranded([Path(h) for h in a.home]), indent=1))
    else:
        print(json.dumps(stranded.adopt(a.by, [Path(h) for h in a.home]), indent=1))


if __name__ == "__main__":
    main()
