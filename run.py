#!/usr/bin/env python3
"""Top-level CLI for the LPU simulation toolchain.

Subcommands:
    sim    --config <yaml> <log>         run the simulator pipeline
    viz    [--open] <log_or_dir>         generate HTML dependency viz
    filter <log> [output]                filter lpu.log → MM-only log

Run from the lpu_sim/ directory (or invoke as `python lpu_sim/run.py ...`).
"""

from __future__ import annotations
import os, sys, argparse
from pathlib import Path

_LPU_DIR = os.path.dirname(os.path.abspath(__file__))
if _LPU_DIR not in sys.path:
    sys.path.insert(0, _LPU_DIR)


def _cmd_sim(args: argparse.Namespace) -> int:
    from pipeline import run_sim_pipeline
    lat = run_sim_pipeline(args.log, args.config,
                           silent=not args.verbose, limit=args.limit,
                           profile=args.profile, sim_verify=args.sim_verify,
                           viz_html=args.viz)
    print(f'latency: {lat}')
    return 0


def _cmd_viz(args: argparse.Namespace) -> int:
    from viz.dep_viz import render
    target = Path(args.target)
    if target.is_file():
        log_files = [target]
    else:
        log_files = sorted(target.rglob('lpu.log'))
    if not log_files:
        print(f'No lpu.log under {target}', file=sys.stderr)
        return 1

    from pipeline import parse_log, build_deps
    for log_path in log_files:
        print(f'Rendering  {log_path} …', end=' ', flush=True)
        insts = parse_log(log_path)
        build_deps(insts)
        out_files = render(log_path, open_html=args.open and log_path is log_files[0])
        print(f"-> {', '.join(p.name for p in out_files)}")
    return 0


def _cmd_filter(args: argparse.Namespace) -> int:
    from filter_log import filter_log, parse_units, default_output
    src = Path(args.log)
    units = parse_units(args.units)
    dst = Path(args.output) if args.output else default_output(src, units)
    kept, total = filter_log(src, dst, units)
    print(f'Filtered {src} -> {dst}  ({kept}/{total} lines kept)')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description='LPU simulation toolchain entry')
    sp = ap.add_subparsers(dest='command', required=True)

    ap_sim = sp.add_parser('sim', help='run the simulator pipeline')
    ap_sim.add_argument('log', help='path to lpu.log')
    ap_sim.add_argument('--config', required=True, help='sim yaml config path')
    ap_sim.add_argument('--limit', type=int, default=None,
                        help='only translate the first N RunInsts (any unit type)')
    ap_sim.add_argument('--verbose', action='store_true', help='verbose sim output')
    ap_sim.add_argument('--profile', action='store_true',
                        help='print per-segment timing breakdown of sim main loop')
    ap_sim.add_argument('--sim-verify', dest='sim_verify', action='store_true',
                        help='disable ch=1 speedup; required when running LD path')
    ap_sim.add_argument('--viz', metavar='OUT.html', default=None,
                        help='capture per-issue records and render visualization HTML')
    ap_sim.set_defaults(func=_cmd_sim)

    ap_viz = sp.add_parser('viz', help='generate dependency HTML viz')
    ap_viz.add_argument('target', help='lpu.log file or directory')
    ap_viz.add_argument('--open', action='store_true', help='open HTML in browser')
    ap_viz.set_defaults(func=_cmd_viz)

    ap_filter = sp.add_parser('filter', help='filter lpu.log by unit set')
    ap_filter.add_argument('log', help='path to lpu.log')
    ap_filter.add_argument('output', nargs='?', help='output path (default: sibling lpu_<units>_only.log)')
    ap_filter.add_argument('--units', default='MM',
                           help='comma-separated units to keep (e.g. MM or LD,ST)')
    ap_filter.set_defaults(func=_cmd_filter)

    args = ap.parse_args()
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
