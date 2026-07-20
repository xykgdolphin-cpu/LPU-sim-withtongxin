#!/usr/bin/env python3
"""Filter an lpu.log to keep instructions related to a given unit set.

Keeps lines that match any of:
  - Config{U}* (any unit U in --units)
  - Run{U}
  - CoreSync where BOTH target and executor unit IDs are in the unit set
"""

from __future__ import annotations
import argparse, re
from pathlib import Path
from typing import Iterable, Set

UNIT_ID = {'LD': 0, 'ST': 1, 'MM': 2, 'PVPU': 3, 'RS': 4, 'DMA': 5}

_TARGET_RE = re.compile(r'target=(\d+)')
_EXECUTOR_RE = re.compile(r'executor=(\d+)')


def _line_matches(line: str, units: Set[str], unit_ids: Set[int]) -> bool:
    for u in units:
        if f'Config{u}' in line or f'Run{u}' in line:
            return True
    if 'CoreSync' in line:
        mt = _TARGET_RE.search(line)
        me = _EXECUTOR_RE.search(line)
        if mt and me and int(mt.group(1)) in unit_ids and int(me.group(1)) in unit_ids:
            return True
    return False


def filter_log(src: Path, dst: Path, units: Iterable[str]) -> tuple[int, int]:
    units_set = {u.upper() for u in units}
    unknown = units_set - UNIT_ID.keys()
    if unknown:
        raise ValueError(f'unknown unit(s): {sorted(unknown)}')
    unit_ids = {UNIT_ID[u] for u in units_set}
    kept = total = 0
    with open(src, errors='replace') as fi, open(dst, 'w') as fo:
        for line in fi:
            total += 1
            if _line_matches(line, units_set, unit_ids):
                fo.write(line)
                kept += 1
    return kept, total


def parse_units(s: str) -> list[str]:
    return [u.strip().upper() for u in s.split(',') if u.strip()]


def default_output(src: Path, units: Iterable[str]) -> Path:
    slug = '_'.join(u.lower() for u in units)
    return src.with_name(f'lpu_{slug}_only.log')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log', help='path to lpu.log')
    ap.add_argument('output', nargs='?', help='output path (default: sibling lpu_<units>_only.log)')
    ap.add_argument('--units', default='MM',
                    help='comma-separated units to keep (e.g. MM or LD,ST)')
    args = ap.parse_args()
    units = parse_units(args.units)
    src = Path(args.log)
    dst = Path(args.output) if args.output else default_output(src, units)
    kept, total = filter_log(src, dst, units)
    print(f'Filtered {src} -> {dst}  ({kept}/{total} lines kept)')


if __name__ == '__main__':
    main()
