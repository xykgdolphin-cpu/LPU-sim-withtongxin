#!/usr/bin/env python3
"""Visualize lpu_sim instruction issue log as a sparse 2D grid.

Two ways to feed it:
  1. Standalone: parse a verbose log file
       python visualize_log.py test.log --html out.html
  2. In-process: imported by pipeline when run.py sim is called with --viz
       (sim writes a list of {tick, group, cmd} records, no log file needed)

Both paths converge in `render(rows, ..., out_path)`. Rows produced by
`parse_verbose_log` and `from_runtime_records` have the same shape:
    {tick, group, level, optype, args}
"""

from __future__ import annotations

import re
import ast
import json
import argparse
import sys
import os
from collections import defaultdict
from typing import Iterable, List, Optional


# ── LEVEL / OPTYPE name maps (mirroring tools/share.py) ────────────────────

LEVEL_NAMES = {
    1: "DE", 2: "RA", 3: "CH", 4: "SYS", 5: "BARRIER",
    6: "MM", 7: "LD", 8: "ST", 9: "PVPU", 10: "RS",
}

DE_RA_CH_OPTYPES = {1: "pu", 2: "reg2buf", 3: "buf2reg", 4: "buf2bk",
                    5: "bk2buf", 6: "bk2gb", 7: "gb2bk"}
SYS_OPTYPES = {1: "host_read", 2: "host_write", 3: "host_write_device_buffer",
               4: "host_read_device_buffer", 5: "host_write_pu_inbuf",
               6: "host_read_mac_reg", 7: "host_write_mac_reg",
               8: "host_read_rank_pu_reg", 9: "host_write_rank_pu_reg"}
MM_OPTYPES = {1: "mm_read", 2: "mm", 3: "mm_write"}
LD_OPTYPES = {1: "ld_config", 2: "ld_read", 3: "ld_write"}
ST_OPTYPES = {1: "st_config", 2: "st_read", 3: "st_write"}
PVPU_OPTYPES = {1: "pvpu_config_fifo", 2: "pvpu_in_write", 3: "pvpu_compute",
                4: "pvpu_out_read", 5: "pvpu_delay_acc"}
RS_OPTYPES = {1: "rs_config", 2: "rs_read", 3: "rs_write"}

OPTYPE_MAP = {
    1: DE_RA_CH_OPTYPES, 2: DE_RA_CH_OPTYPES, 3: DE_RA_CH_OPTYPES,
    4: SYS_OPTYPES, 5: DE_RA_CH_OPTYPES,
    6: MM_OPTYPES, 7: LD_OPTYPES, 8: ST_OPTYPES, 9: PVPU_OPTYPES,
    10: RS_OPTYPES,
}


# ── Param schemas (level, optype) → flat name list ─────────────────────────
# For ops where one positional arg is itself a tuple, NESTED_EXPAND tells
# build_params() to flatten that tuple into successive named slots.

SCHEMAS = {
    # MM
    ("MM", "mm_read"):  ["bank_id", "sub_bank_id", "row_id", "read_channel", "pingpong_group", "cycle"],
    ("MM", "mm"):       ["read_pingpong_group", "write_pingpong_group", "cycle"],
    ("MM", "mm_write"): ["bank_id", "sub_bank_id", "row_id", "write_channel", "pingpong_group", "cycle"],
    # LD
    ("LD", "ld_config"): ["writes_required"],
    ("LD", "ld_read"):   ["mc_group", "dmc", "mc", "row", "col",
                          "line_idx", "chan_id", "col_len"],
    ("LD", "ld_write"):  ["bank", "subbank", "row",
                          "line_idx", "chans_needed", "write_count"],
    # ST
    ("ST", "st_config"): ["writes_required"],
    ("ST", "st_read"):   ["bank", "subbank", "row",
                          "line_idx", "chan_id", "read_count"],
    ("ST", "st_write"):  ["mc_group", "dmc", "mc", "row", "col",
                          "line_idx", "sub_chan_id", "chans_needed", "col_len"],
    # PVPU
    ("PVPU", "pvpu_config_fifo"): ["in_writes_required", "in_lane_mask",
                                     "out_writes_required", "out_active"],
    ("PVPU", "pvpu_in_write"):    ["bank", "subbank", "row",
                                     "line_idx", "lane_id", "cycle"],
    ("PVPU", "pvpu_compute"):     ["in_line_idx", "out_line_idx",
                                     "has_input", "has_output",
                                     "latency", "active_lanes", "cycle"],
    ("PVPU", "pvpu_out_read"):    ["bank", "subbank", "row",
                                     "line_idx", "lane_id", "cycle"],
    ("PVPU", "pvpu_delay_acc"):   ["mode"],
    # RS
    ("RS", "rs_config"): ["num_active_rows", "drain_count", "capacity_per_row"],
    ("RS", "rs_read"):   ["bank", "subbank", "row", "cycle"],
    ("RS", "rs_write"):  ["bank", "subbank", "row", "row_id_in_fifo",
                          "drain_count", "cycle"],
    # DE
    ("DE", "pu"):       ["ch_id", "ra_id", "de_id", "pu:(num,mask)",
                         "op1:(bank,row_id,col_offset)", "op2:(bank,row_id,col_offset)",
                         "col_num", "auto_precharge"],
    ("DE", "reg2buf"):  ["ch_id", "ra_id", "de_id", "pu:(num,mask)", "buffer_addr"],
    ("DE", "buf2reg"):  ["ch_id", "ra_id", "de_id", "pu:(num,mask)", "buffer_addr"],
    ("DE", "buf2bk"):   ["ch_id", "ra_id", "de_id", "pu:(num,mask)",
                         "op:(bank,row_id,col_offset)", "(is_input,buf_addr,col_len)", "auto_precharge"],
    ("DE", "bk2buf"):   ["ch_id", "ra_id", "de_id", "pu:(num,mask)",
                         "op:(bank,row_id,col_offset)", "(is_input,buf_addr,col_len)", "auto_precharge"],
    ("DE", "bk2gb"):    ["ch_id", "ra_id", "de_id", "bank_id",
                         "op:(row_id,col_offset)", "gb_col_offset", "col_num", "auto_precharge"],
    ("DE", "gb2bk"):    ["ch_id", "ra_id", "de_id", "bank_mask",
                         "op:(row_id,col_offset)", "gb_col_offset", "col_num", "auto_precharge"],
    # RA
    ("RA", "pu"):       ["ch_id", "ra_id", "pu:(num,mask)",
                         "op1:(device,bank,row_id,col_offset)",
                         "op2:(device,bank,row_id,col_offset)",
                         "col_num", "auto_precharge"],
    # SYS
    ("SYS", "host_read"):                ["ch_id", "ra_id", "device_mask",
                                          "bank_id", "row_id", "col_offset", "col_num", "auto_precharge"],
    ("SYS", "host_write"):               ["ch_id", "ra_id", "device_mask",
                                          "bank_mask", "row_id", "col_offset", "col_num", "auto_precharge"],
    ("SYS", "host_write_device_buffer"): ["ch_id", "ra_id", "device_mask", "buffer_addr", "col_num"],
    ("SYS", "host_read_device_buffer"):  ["ch_id", "ra_id", "device_mask", "buffer_addr", "col_num"],
    ("SYS", "host_write_pu_inbuf"):      ["ch_id", "ra_id", "device_mask", "pu_mask", "col_offset", "col_num"],
    ("SYS", "host_read_mac_reg"):        ["ch_id", "ra_id", "device_mask", "pu_mask"],
    ("SYS", "host_write_mac_reg"):       ["ch_id", "ra_id", "device_mask", "pu_mask"],
    ("SYS", "host_read_rank_pu_reg"):    ["ch_id", "ra_id", "rank_pu_mask"],
    ("SYS", "host_write_rank_pu_reg"):   ["ch_id", "ra_id", "rank_pu_mask"],
}

# {(level, optype): {orig_arg_index: number_of_slots_to_consume}}
# build_params expands these tuple-shaped args into N successive named slots.
NESTED_EXPAND = {
    ("LD", "ld_read"):  {0: 5},   # dram_addr = (mc_group, dmc, mc, row, col)
    ("LD", "ld_write"): {0: 3},   # sram_addr = (bank, subbank, row)
    ("ST", "st_read"):  {0: 3},
    ("ST", "st_write"): {0: 5},
    ("PVPU", "pvpu_in_write"): {0: 3},   # sram_addr = (bank, subbank, row)
    ("PVPU", "pvpu_out_read"): {0: 3},
    ("RS", "rs_read"):  {0: 3},          # sram_addr = (bank, subbank, row)
    ("RS", "rs_write"): {0: 3},
}


# ── Standalone path: parse verbose log file ────────────────────────────────

HEAD_RE = re.compile(
    r"tick:\s*(\d+),\s*group:\s*(\d+),\s*cmd:\s*\((.*)\)\s*$"
)
ENUM_RE = re.compile(r"<(?:LEVEL|OPTYPE)\.\w+:\s*(\d+)>")


def parse_cmd_tuple(body: str):
    """Parse the inside of `cmd: (...)`. Replaces `<LEVEL.X: N>` repr with the
    integer N so the rest can be safely evaluated as a Python tuple."""
    safe = ENUM_RE.sub(lambda m: m.group(1), body)
    try:
        return ast.literal_eval("(" + safe + ")")
    except Exception:
        return None


def parse_verbose_log(path):
    """Read a verbose sim log file → list of row dicts + (max_tick, max_group)."""
    rows = []
    max_tick = -1
    max_group = -1
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            m = HEAD_RE.match(line)
            if not m:
                continue
            tick = int(m.group(1))
            group = int(m.group(2))
            tup = parse_cmd_tuple(m.group(3))
            if tup is None or len(tup) < 2:
                continue
            level_val, optype_val = tup[0], tup[1]
            args = list(tup[2:])
            level_name = LEVEL_NAMES.get(level_val, str(level_val))
            optype_name = OPTYPE_MAP.get(level_val, {}).get(optype_val, str(optype_val))
            rows.append({
                "tick": tick, "group": group,
                "level": level_name, "optype": optype_name,
                "args": args,
            })
            max_tick = max(max_tick, tick)
            max_group = max(max_group, group)
    return rows, max_tick, max_group


# ── In-process path: convert sim's runtime records ─────────────────────────

def from_runtime_records(records):
    """Convert sim()'s viz_records (list of {tick, group, cmd}) into row dicts.

    `cmd` is the actual Python tuple emitted by translators; cmd[0] / cmd[1] are
    LEVEL / OPTYPE Enum members. We use .value (not .name) since OPTYPE values
    are aliased across LEVELs (e.g. OPTYPE.ld_read == OPTYPE.reg2buf == 2);
    the canonical name comes from OPTYPE_MAP indexed by LEVEL value.
    """
    rows = []
    max_tick = -1
    max_group = -1
    for rec in records:
        cmd = rec["cmd"]
        if not isinstance(cmd, tuple) or len(cmd) < 2:
            continue
        level_val = cmd[0].value if hasattr(cmd[0], "value") else cmd[0]
        optype_val = cmd[1].value if hasattr(cmd[1], "value") else cmd[1]
        args = list(cmd[2:])
        level_name = LEVEL_NAMES.get(level_val, str(level_val))
        optype_name = OPTYPE_MAP.get(level_val, {}).get(optype_val, str(optype_val))
        tick = int(rec["tick"])        # coerce numpy scalars to Python int
        group = int(rec["group"])
        rows.append({
            "tick": tick, "group": group,
            "level": level_name, "optype": optype_name,
            "args": args,
        })
        if tick > max_tick: max_tick = tick
        if group > max_group: max_group = group
    return rows, max_tick, max_group


# ── Tick column compression ────────────────────────────────────────────────

def build_columns(active_ticks, tick_start, tick_end, gap_threshold):
    """Return list of columns: ('tick', t) | ('gap', first, last, n)."""
    active = sorted(set(active_ticks))
    cols = []
    cursor = tick_start
    for t in active:
        if t < tick_start or t > tick_end:
            continue
        if cursor < t:
            run_len = t - cursor
            if run_len >= gap_threshold:
                cols.append(("gap", cursor, t - 1, run_len))
            else:
                for x in range(cursor, t):
                    cols.append(("tick", x))
        cols.append(("tick", t))
        cursor = t + 1
    if cursor <= tick_end:
        run_len = tick_end - cursor + 1
        if run_len >= gap_threshold:
            cols.append(("gap", cursor, tick_end, run_len))
        else:
            for x in range(cursor, tick_end + 1):
                cols.append(("tick", x))
    return cols


# ── Param flattening ───────────────────────────────────────────────────────

def to_jsonable(v):
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): to_jsonable(val) for k, val in v.items()}
    return v


def build_params(level, optype, args):
    """Pair args with schema names. Returns [[name, val], ...] or None.

    If NESTED_EXPAND specifies positions where args are tuples, expand them
    into successive named slots. Example for LD.ld_read with arg[0] = (a,b,c,d,e):
        ["mc_group","dmc","mc","row","col","line_idx","chan_id","col_len"]
        ↑ first 5 names consume the unpacked tuple, remaining names take args[1:].
    """
    schema = SCHEMAS.get((level, optype))
    if schema is None:
        return None
    expand = NESTED_EXPAND.get((level, optype), {})

    flat = []
    for i, a in enumerate(args):
        if i in expand:
            need = expand[i]
            if isinstance(a, (list, tuple)) and len(a) >= need:
                flat.extend(a[:need])
                if len(a) > need:
                    flat.extend(a[need:])  # keep overflow visible
            else:
                # arg wasn't a tuple as expected — pad with the original
                flat.append(a)
        else:
            flat.append(a)

    pairs = []
    for i, name in enumerate(schema):
        if i < len(flat):
            pairs.append([name, to_jsonable(flat[i])])
        else:
            pairs.append([name, None])
    for j in range(len(schema), len(flat)):
        pairs.append([f"extra[{j}]", to_jsonable(flat[j])])
    return pairs


# ── Text grid (kept for CLI compatibility) ─────────────────────────────────

def render_text(rows, columns, groups):
    grid = defaultdict(dict)
    for r in rows:
        grid[r["group"]][r["tick"]] = f'{r["level"]}.{r["optype"]}'

    def col_label(c):
        if c[0] == "tick":
            return f"t={c[1]}"
        return f"…{c[3]} ticks…"

    headers = [col_label(c) for c in columns]
    labels = [grid[g].get(c[1], "") if c[0] == "tick" else "" for g in groups for c in columns]
    col_w = max((len(s) for s in labels + headers), default=6)
    col_w = max(col_w, 6)
    group_col_w = max((len(f"Group {g}") for g in groups), default=7)

    header = " " * group_col_w + " | " + " | ".join(h.center(col_w) for h in headers)
    sep = "-" * len(header)
    print(sep); print(header); print(sep)
    for g in groups:
        cells = []
        for c in columns:
            if c[0] == "tick":
                cells.append(grid[g].get(c[1], "").center(col_w))
            else:
                cells.append("~".center(col_w))
        print(f"Group {g}".ljust(group_col_w) + " | " + " | ".join(cells))
    print(sep)


# ── HTML template ──────────────────────────────────────────────────────────

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>LPU Sim Issue Log</title>
<style>
  :root {
    --bg: #fafafa; --fg: #1f2328; --muted: #6b7280; --border: #e5e7eb;
    --row-stripe: #f3f4f6; --accent: #2563eb;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 12px 16px;
    background: var(--bg); color: var(--fg);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
  }
  h1 { font-size: 16px; margin: 0 0 4px; }
  .meta { color: var(--muted); margin-bottom: 8px; font-size: 12px; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .legend .chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 10px; border-radius: 999px;
    font-size: 11px; border: 1px solid var(--border); background: #fff;
  }
  .legend .swatch { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .toolbar {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
    padding: 6px 10px; margin-bottom: 8px;
    background: #fff; border: 1px solid var(--border); border-radius: 8px;
    font-size: 12px;
  }
  .toolbar label { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); }
  .toolbar input[type="number"] {
    font-family: ui-monospace, monospace; font-size: 12px;
    padding: 3px 6px; border: 1px solid var(--border); border-radius: 4px;
    background: #fff; color: var(--fg); width: 100px;
  }
  .toolbar input[type="range"] { width: 130px; vertical-align: middle; }
  .toolbar .zoom-val { display: inline-block; min-width: 30px; text-align: right; font-family: ui-monospace, monospace; }
  .toolbar button {
    padding: 4px 10px; border: 1px solid var(--border); border-radius: 4px;
    background: #fff; cursor: pointer; font-size: 12px;
  }
  .toolbar button:hover { border-color: var(--accent); color: var(--accent); }
  .toolbar .sep { width: 1px; height: 20px; background: var(--border); }
  .toolbar .hint { color: var(--muted); font-size: 11px; }
  .canvas-wrap {
    overflow: auto;
    border: 1px solid var(--border); border-radius: 8px;
    background: #fff;
    height: 60vh; position: relative;
  }
  .canvas-spacer { position: relative; }
  /* The canvas tracks the viewport (sticky), the spacer drives scrollbars. */
  #canvas {
    position: sticky; top: 0; left: 0;
    display: block; cursor: crosshair;
  }
  /* Lookup panel */
  .lookup-panel {
    margin-top: 10px;
    background: #fff; border: 1px solid var(--border); border-radius: 8px;
    overflow: hidden;
  }
  .lookup-form {
    padding: 8px 12px; border-bottom: 1px solid var(--border);
    display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
    font-size: 12px;
  }
  .lookup-form label { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); }
  .lookup-form input, .lookup-form select {
    font-family: ui-monospace, monospace; font-size: 12px;
    padding: 3px 6px; border: 1px solid var(--border); border-radius: 4px;
    background: #fff;
  }
  .lookup-form input { width: 100px; }
  .lookup-form select { min-width: 220px; }
  .lookup-form button {
    padding: 4px 12px; border: 1px solid var(--accent); background: var(--accent); color: #fff;
    border-radius: 4px; cursor: pointer; font-size: 12px;
  }
  .lookup-result { padding: 12px; max-height: 35vh; overflow: auto; font-size: 12px; }
  .lookup-result h3 { margin: 0 0 8px; font-size: 14px; font-family: ui-monospace, monospace; }
  .lookup-result h3 .muted { color: var(--muted); font-size: 12px; font-weight: 400; }
  .lookup-result table.params { width: 100%; border-collapse: collapse; font-family: ui-monospace, monospace; font-size: 11px; }
  .lookup-result table.params td, .lookup-result table.params th {
    border-bottom: 1px solid var(--border); padding: 5px 8px; vertical-align: top; text-align: left;
  }
  .lookup-result table.params th { width: 200px; color: var(--muted); font-weight: 500; }
  .lookup-result table.params td { word-break: break-all; }
  .lookup-result pre.raw {
    margin: 8px 0 0; background: #0f172a; color: #e2e8f0;
    padding: 8px 10px; border-radius: 4px;
    font-family: ui-monospace, monospace; font-size: 11px;
    overflow-x: auto; white-space: pre-wrap;
  }
  .lookup-result details {
    border: 1px solid var(--border); border-radius: 4px; margin-bottom: 6px;
  }
  .lookup-result details summary {
    cursor: pointer; padding: 5px 8px; background: var(--row-stripe);
    font-family: ui-monospace, monospace;
  }
  .lookup-result details[open] summary { border-bottom: 1px solid var(--border); }
  .lookup-result details > div { padding: 8px; }
  .lookup-result .placeholder { color: var(--muted); font-style: italic; }
</style>
</head>
<body>
<h1>LPU Sim — Instruction Issue Log</h1>
<div class="meta" id="meta"></div>
<div class="legend" id="legend"></div>
<div class="toolbar">
  <label>Jump to tick:
    <input type="number" id="jumpTick" placeholder="cycle">
    <button id="jumpBtn">Go</button>
  </label>
  <span class="sep"></span>
  <label>H-zoom: <input type="range" id="zoomX" min="1" max="40" value="6" step="1"><span class="zoom-val" id="zoomXVal">6</span>px/col</label>
  <label>V-zoom: <input type="range" id="zoomY" min="6" max="60" value="14" step="1"><span class="zoom-val" id="zoomYVal">14</span>px/row</label>
  <span class="sep"></span>
  <span class="hint">Click anywhere on the canvas to inspect a cell · scroll to pan</span>
</div>
<div class="canvas-wrap" id="canvasWrap">
  <div class="canvas-spacer" id="spacer">
    <canvas id="canvas"></canvas>
  </div>
</div>
<div class="lookup-panel">
  <div class="lookup-form">
    <label>Tick: <input type="number" id="qTick" placeholder="cycle"></label>
    <label>Row: <select id="qRole"></select></label>
    <button id="qBtn">Lookup</button>
    <span class="hint">Or click anywhere on the canvas above.</span>
  </div>
  <div class="lookup-result" id="qResult">
    <div class="placeholder">No selection. Click the canvas or use the form above.</div>
  </div>
</div>

<script>
// DATA is injected inline (canvas-only payload); ROWS is loaded lazily
// from a sidecar on the first cell-click that needs per-cmd args.
var DATA = __INLINE_DATA__;
var ROWS = null;
var ROWS_SRC = "__ROWS_SRC__";
var rowsLoadPromise = null;
function ensureRows() {
  if (ROWS !== null) return Promise.resolve(ROWS);
  if (rowsLoadPromise) return rowsLoadPromise;
  rowsLoadPromise = new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = ROWS_SRC;
    s.onload = () => { ROWS = window.ROWS_DATA || null; resolve(ROWS); };
    s.onerror = () => reject(new Error("Failed to load " + ROWS_SRC));
    document.head.appendChild(s);
  });
  return rowsLoadPromise;
}
</script>
<script>
const PALETTE = [
  "#2563eb", "#059669", "#dc2626", "#d97706", "#7c3aed",
  "#0891b2", "#db2777", "#65a30d", "#9333ea", "#ea580c",
  "#0d9488", "#4f46e5", "#be185d", "#84cc16",
];
const ACCENT = "#2563eb";

const LABEL_W = 100;
const HEADER_H = 18;

const wrap = document.getElementById("canvasWrap");
const spacer = document.getElementById("spacer");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let zoomX = parseInt(document.getElementById("zoomX").value, 10);
let zoomY = parseInt(document.getElementById("zoomY").value, 10);

// Convert legend palette colors once
const palette = PALETTE;

// ── Locally-rebuilt indices (kept out of DATA to slim inline payload) ──
// cellMap   : "role_tick" → index into DATA.cells
// tickToCol : tick → column index (for jump-to-tick + draw)
// roleTicks : role → [tick, tick, ...] sorted ascending (for per-row draw)
// colorLabel: color index → "LEVEL.optype" (cells omit label to save bytes)
const cellMap = {};
const tickToCol = {};
const roleTicks = [];
const colorLabel = [];
(function rebuildIndices() {
  for (let i = 0; i < DATA.columns.length; i++) {
    const c = DATA.columns[i];
    if (c.kind === "tick") tickToCol[c.tick] = i;
  }
  for (let r = 0; r < DATA.roleLabels.length; r++) roleTicks.push([]);
  DATA.legend.forEach(({label, colorIdx}) => { colorLabel[colorIdx] = label; });
  // DATA.cells is emitted by Python sorted by (role, tick), so per-role
  // roleTicks lists come out ascending without extra sorting.
  for (let i = 0; i < DATA.cells.length; i++) {
    const c = DATA.cells[i];
    cellMap[c.role + "_" + c.tick] = i;
    if (roleTicks[c.role]) roleTicks[c.role].push(c.tick);
  }
})();
function cellIndices(c) { return c.indices || [c.idx]; }
function cellLabel(c)   { return colorLabel[c.color] || ""; }
function cellStack(c)   { return c.stack || 1; }

// ── meta + legend ──
(function buildMeta() {
  const gapCount = DATA.columns.filter(c => c.kind === "gap").length;
  const cmdStr = (DATA.cmdCount != null) ? DATA.cmdCount : "(n/a)";
  document.getElementById("meta").textContent =
    `${cmdStr} cmds · ${DATA.cells.length} cells in ${DATA.roleLabels.length} ${DATA.merged ? "merged role rows" : "groups"}` +
    ` · ticks ${DATA.tickStart}–${DATA.tickEnd}` +
    (gapCount ? ` · ${gapCount} empty range${gapCount > 1 ? "s" : ""} collapsed` : "");
  const legend = document.getElementById("legend");
  DATA.legend.forEach(({label, colorIdx}) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.innerHTML = `<span class="swatch" style="background:${palette[colorIdx % palette.length]}"></span>${label}`;
    legend.appendChild(chip);
  });
  if (DATA.merged) {
    const chip = document.createElement("span");
    chip.className = "chip"; chip.title = "first cmd of a new RunInst within the same merged row";
    chip.innerHTML = `<span style="display:inline-block;width:10px;height:14px;background:#fff;border-left:3px solid var(--accent);vertical-align:middle"></span><span style="color:var(--muted)">RunInst boundary</span>`;
    legend.appendChild(chip);
  }
})();

// ── Virtual size: spacer drives scrollbar range, canvas tracks viewport ──
function totalW() { return LABEL_W + DATA.columns.length * zoomX; }
function totalH() { return HEADER_H + DATA.roleLabels.length * zoomY; }

function resize() {
  const dpr = window.devicePixelRatio || 1;
  const vw = wrap.clientWidth;
  const vh = wrap.clientHeight;
  canvas.width = Math.ceil(vw * dpr);
  canvas.height = Math.ceil(vh * dpr);
  canvas.style.width = vw + "px";
  canvas.style.height = vh + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  spacer.style.width = totalW() + "px";
  spacer.style.height = totalH() + "px";
  draw();
}

let drawScheduled = false;
function scheduleDraw() {
  if (drawScheduled) return;
  drawScheduled = true;
  requestAnimationFrame(() => { drawScheduled = false; draw(); });
}

function draw() {
  const sx = wrap.scrollLeft;
  const sy = wrap.scrollTop;
  const vw = wrap.clientWidth;
  const vh = wrap.clientHeight;

  // White background
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, vw, vh);

  // Visible col/row range (in virtual coords)
  const firstCol = Math.max(0, Math.floor((sx + LABEL_W - LABEL_W) / zoomX));
  const lastCol = Math.min(DATA.columns.length - 1,
                           Math.floor((sx + vw - LABEL_W) / zoomX));
  const firstRow = Math.max(0, Math.floor(sy / zoomY));
  const lastRow = Math.min(DATA.roleLabels.length - 1,
                           Math.floor((sy + vh - HEADER_H) / zoomY));

  // Row stripes (background for even rows). Cover the cells area only.
  for (let r = firstRow; r <= lastRow; r++) {
    if (r % 2 === 1) {
      ctx.fillStyle = "#f3f4f6";
      const y = HEADER_H + r * zoomY - sy;
      ctx.fillRect(LABEL_W, y, vw - LABEL_W, zoomY);
    }
  }

  // Gap-column shading
  ctx.fillStyle = "#eef2f7";
  for (let i = firstCol; i <= lastCol; i++) {
    const c = DATA.columns[i];
    if (c.kind !== "gap") continue;
    const x = LABEL_W + i * zoomX - sx;
    ctx.fillRect(x, HEADER_H, zoomX, vh - HEADER_H);
  }

  // Cells: iterate per visible row using roleTicks index for speed
  for (let r = firstRow; r <= lastRow; r++) {
    const ticks = roleTicks[r] || [];
    const y = HEADER_H + r * zoomY - sy;
    for (const t of ticks) {
      const colIdx = tickToCol[t];
      if (colIdx === undefined) continue;
      if (colIdx < firstCol || colIdx > lastCol) continue;
      const cidx = cellMap[r + "_" + t];
      const c = DATA.cells[cidx];
      const x = LABEL_W + colIdx * zoomX - sx;
      ctx.fillStyle = palette[c.color % palette.length];
      ctx.fillRect(x, y, zoomX, zoomY);
      if (c.boundary && zoomX >= 2) {
        ctx.fillStyle = ACCENT;
        ctx.fillRect(x, y, Math.max(1, Math.floor(zoomX / 3)), zoomY);
      }
      if (c.stack && c.stack > 1 && zoomX >= 3 && zoomY >= 3) {
        ctx.fillStyle = "rgba(0,0,0,0.55)";
        ctx.fillRect(x + zoomX - 3, y + zoomY - 3, 2, 2);
      }
    }
  }

  // Sticky overlays. Draw OVER everything that's underneath in the scroll area.
  // Tick ruler (top strip)
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, vw, HEADER_H);
  ctx.strokeStyle = "#e5e7eb";
  ctx.beginPath(); ctx.moveTo(0, HEADER_H - 0.5); ctx.lineTo(vw, HEADER_H - 0.5); ctx.stroke();
  ctx.fillStyle = "#6b7280";
  ctx.font = "10px ui-monospace, monospace";
  ctx.textBaseline = "alphabetic";
  const labelStrideCols = Math.max(1, Math.ceil(64 / zoomX));
  for (let i = firstCol; i <= lastCol; i++) {
    if (i % labelStrideCols !== 0) continue;
    const c = DATA.columns[i];
    if (c.kind !== "tick") continue;
    const x = LABEL_W + i * zoomX - sx;
    ctx.fillText("t=" + c.tick, x + 2, HEADER_H - 4);
  }

  // Row label strip (left)
  ctx.fillStyle = "#fcfcfc";
  ctx.fillRect(0, 0, LABEL_W, vh);
  ctx.strokeStyle = "#e5e7eb";
  ctx.beginPath(); ctx.moveTo(LABEL_W - 0.5, 0); ctx.lineTo(LABEL_W - 0.5, vh); ctx.stroke();
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillStyle = "#1f2328";
  for (let r = firstRow; r <= lastRow; r++) {
    const y = HEADER_H + r * zoomY - sy;
    if (r % 2 === 1) {
      ctx.fillStyle = "#f3f4f6";
      ctx.fillRect(0, y, LABEL_W - 1, zoomY);
    }
    ctx.fillStyle = "#1f2328";
    ctx.fillText(DATA.roleLabels[r].slice(0, 13), 4, y + zoomY - Math.max(3, (zoomY - 9) / 2));
  }

  // Top-left corner cover
  ctx.fillStyle = "#fcfcfc";
  ctx.fillRect(0, 0, LABEL_W, HEADER_H);
  ctx.strokeStyle = "#e5e7eb";
  ctx.strokeRect(0.5, 0.5, LABEL_W - 1, HEADER_H - 1);
}

// ── Scroll / resize wiring ──
wrap.addEventListener("scroll", scheduleDraw);
window.addEventListener("resize", () => { resize(); });

// ── Zoom sliders ──
document.getElementById("zoomX").addEventListener("input", e => {
  zoomX = parseInt(e.target.value, 10);
  document.getElementById("zoomXVal").textContent = zoomX;
  resize();
});
document.getElementById("zoomY").addEventListener("input", e => {
  zoomY = parseInt(e.target.value, 10);
  document.getElementById("zoomYVal").textContent = zoomY;
  resize();
});

// ── Click on canvas → fill form + lookup ──
canvas.addEventListener("click", async e => {
  const rect = canvas.getBoundingClientRect();
  const cx = e.clientX - rect.left;
  const cy = e.clientY - rect.top;
  const sx = wrap.scrollLeft;
  const sy = wrap.scrollTop;
  if (cx < LABEL_W || cy < HEADER_H) return;
  const colIdx = Math.floor((cx + sx - LABEL_W) / zoomX);
  const roleIdx = Math.floor((cy + sy - HEADER_H) / zoomY);
  if (colIdx < 0 || colIdx >= DATA.columns.length) return;
  if (roleIdx < 0 || roleIdx >= DATA.roleLabels.length) return;
  const c = DATA.columns[colIdx];
  if (c.kind !== "tick") return;
  const cidx = cellMap[roleIdx + "_" + c.tick];
  document.getElementById("qTick").value = c.tick;
  document.getElementById("qRole").value = roleIdx + "";
  if (cidx === undefined) {
    showResultPlaceholder(`No cmd at tick ${c.tick} in row "${DATA.roleLabels[roleIdx]}". Use the form to pick a nearby cell.`);
    return;
  }
  if (ROWS === null) showResultPlaceholder("Loading per-cmd args…");
  await ensureRows().catch(err => showResultPlaceholder("Failed to load per-cmd args: " + err.message));
  showCellResult(cidx);
});

// ── Jump to tick (scrolls the wrap) ──
function scrollToTick(tick) {
  let col = -1;
  if (tickToCol[tick] !== undefined) col = tickToCol[tick];
  else {
    let bestDist = Infinity;
    DATA.columns.forEach((c, i) => {
      if (c.kind !== "tick") return;
      const d = Math.abs(c.tick - tick);
      if (d < bestDist) { bestDist = d; col = i; }
    });
  }
  if (col < 0) return;
  const xVirt = LABEL_W + col * zoomX + zoomX / 2;
  const targetLeft = Math.max(0, xVirt - wrap.clientWidth / 2);
  wrap.scrollTo({left: targetLeft, behavior: "auto"});
}
document.getElementById("jumpBtn").addEventListener("click", () => {
  const t = parseInt(document.getElementById("jumpTick").value, 10);
  if (!isNaN(t)) scrollToTick(t);
});
document.getElementById("jumpTick").addEventListener("keydown", e => {
  if (e.key === "Enter") document.getElementById("jumpBtn").click();
});

// ── Lookup form ──
const qRole = document.getElementById("qRole");
DATA.roleLabels.forEach((label, i) => {
  const ticks = roleTicks[i] || [];
  const opt = document.createElement("option");
  opt.value = i + "";
  opt.textContent = `${label} (${ticks.length} cells)`;
  qRole.appendChild(opt);
});

document.getElementById("qBtn").addEventListener("click", runLookup);
document.getElementById("qTick").addEventListener("keydown", e => {
  if (e.key === "Enter") runLookup();
});

async function runLookup() {
  const t = parseInt(document.getElementById("qTick").value, 10);
  const r = parseInt(qRole.value, 10);
  if (isNaN(t) || isNaN(r)) {
    showResultPlaceholder("Enter a cycle and pick a row, then press Lookup.");
    return;
  }
  let cidx = cellMap[r + "_" + t];
  let prefix = "";
  if (cidx === undefined) {
    const ticks = roleTicks[r] || [];
    if (ticks.length === 0) {
      showResultPlaceholder(`Row "${DATA.roleLabels[r]}" has no cmds.`);
      return;
    }
    let nearest = ticks[0], bestDist = Math.abs(ticks[0] - t);
    for (const tt of ticks) {
      const d = Math.abs(tt - t);
      if (d < bestDist) { bestDist = d; nearest = tt; }
    }
    cidx = cellMap[r + "_" + nearest];
    prefix = `<div class="placeholder">No cmd at tick ${t} in "${DATA.roleLabels[r]}". Showing nearest: tick ${nearest} (Δ${bestDist}).</div>`;
    scrollToTick(nearest);
  } else {
    scrollToTick(t);
  }
  if (ROWS === null) showResultPlaceholder("Loading per-cmd args…");
  await ensureRows().catch(err => showResultPlaceholder("Failed to load per-cmd args: " + err.message));
  showCellResult(cidx, prefix);
}

function showResultPlaceholder(msg) {
  document.getElementById("qResult").innerHTML =
    `<div class="placeholder">${escapeHtml(msg)}</div>`;
}

function showCellResult(cidx, prefixHtml) {
  const c = DATA.cells[cidx];
  const result = document.getElementById("qResult");
  const indices = cellIndices(c);
  const label = cellLabel(c);
  // Group(s) shown in the H3 header so single-cmd cells expose this metadata
  // too (previously only the stacked path mentioned it, in <details> summaries).
  // ROWS is guaranteed non-null here: callers await ensureRows() first.
  let groupInfo = "";
  if (ROWS !== null) {
    const groups = [...new Set(indices.map(i => ROWS[i].group))];
    if (groups.length === 1) {
      groupInfo = ` · group ${groups[0]}`;
    } else if (groups.length <= 6) {
      groupInfo = ` · groups [${groups.join(", ")}]`;
    } else {
      groupInfo = ` · ${groups.length} distinct groups`;
    }
  }
  let html = prefixHtml || "";
  html += `<h3>${escapeHtml(label)} <span class="muted">· row "${escapeHtml(DATA.roleLabels[c.role])}" · tick ${c.tick}${groupInfo}`;
  if (indices.length > 1) html += ` · ${indices.length} cmds stacked`;
  if (c.boundary) html += ` · RunInst boundary`;
  html += `</span></h3>`;
  if (ROWS === null) {
    html += `<div class="placeholder">Per-cmd args still loading…</div>`;
  } else if (indices.length === 1) {
    html += renderCmdDetails(ROWS[indices[0]]);
  } else {
    indices.forEach((idx, i) => {
      const r = ROWS[idx];
      const open = (i === 0) ? " open" : "";
      html += `<details${open}><summary>[${i}] ${escapeHtml(r.level + "." + r.optype)} · group ${r.group}</summary><div>` +
        renderCmdDetails(r) + `</div></details>`;
    });
  }
  result.innerHTML = html;
}

function renderCmdDetails(r) {
  const key = r.level + "." + r.optype;
  const schema = DATA.schemas ? DATA.schemas[key] : null;
  const expand = (DATA.nestedExpand && DATA.nestedExpand[key]) || null;
  let html = `<table class="params"><tbody>`;
  if (schema && r.args) {
    const flat = [];
    r.args.forEach((a, i) => {
      const need = expand ? expand[i] : undefined;
      if (need && Array.isArray(a) && a.length >= need) {
        for (let k = 0; k < need; k++) flat.push(a[k]);
        for (let k = need; k < a.length; k++) flat.push(a[k]);
      } else {
        flat.push(a);
      }
    });
    schema.forEach((name, i) => {
      const v = i < flat.length ? flat[i] : null;
      html += `<tr><th>${escapeHtml(name)}</th><td>${escapeHtml(fmtVal(v))}</td></tr>`;
    });
    for (let j = schema.length; j < flat.length; j++) {
      html += `<tr><th>extra[${j}]</th><td>${escapeHtml(fmtVal(flat[j]))}</td></tr>`;
    }
  } else if (r.args) {
    r.args.forEach((v, i) => {
      html += `<tr><th>arg[${i}]</th><td>${escapeHtml(fmtVal(v))}</td></tr>`;
    });
  } else {
    html += `<tr><th>(no args)</th><td><i class="placeholder">no per-cmd data available</i></td></tr>`;
  }
  html += `</tbody></table>`;
  if (r.args) {
    const argStr = r.args.map(fmtVal).join(", ");
    html += `<pre class="raw">(LEVEL.${escapeHtml(r.level)}, OPTYPE.${escapeHtml(r.optype)}, ${escapeHtml(argStr)})</pre>`;
  }
  return html;
}

function fmtVal(v) {
  if (Array.isArray(v)) {
    if (v.length > 0 && v.every(x => x === true || x === false)) {
      const on = v.reduce((s, b) => s + (b ? 1 : 0), 0);
      return `[${v.map(b => b ? "1" : "0").join("")}]  (${on}/${v.length} enabled)`;
    }
    return "[" + v.map(fmtVal).join(", ") + "]";
  }
  if (typeof v === "object" && v !== null) return JSON.stringify(v);
  return String(v);
}
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

// Initial draw
resize();
</script>
</body>
</html>
"""


# ── Render: build payload (Python-side aggregations) + emit HTML ───────────

def derive_role(level, optype, args):
    """Return (sort_key, label) for the merged-row a cmd should land on.

    Inspects cmd args directly so that unit RunInsts whose translators dropped
    empty groups still align by SEMANTIC role (not by position-in-output).
    sort_key is a tuple chosen so sorted(sort_keys) gives the natural row
    layout: LD section first (config, reads by chan, writes by bank), then MM,
    then PVPU (config / per-lane in / compute / per-lane out), then ST.
    Returns None if the cmd doesn't fit any known schema.
    """
    if level == "LD":
        if optype == "ld_config":
            return ((0, 0, 0), "LD config")
        if optype == "ld_read" and len(args) >= 3:
            chan = args[2]
            return ((0, 1, chan), f"LD read ch{chan}")
        if optype == "ld_write" and args and isinstance(args[0], (list, tuple)):
            bank = args[0][0]
            return ((0, 2, bank), f"LD write bk{bank}")
    elif level == "MM":
        if optype == "mm_read" and len(args) >= 4:
            ch = args[3]
            return ((1, 0, ch), f"MM read ch{ch}")
        if optype == "mm":
            return ((1, 1, 0), "MM compute")
        if optype == "mm_write" and len(args) >= 4:
            ch = args[3]
            return ((1, 2, ch), f"MM write ch{ch}")
    elif level == "PVPU":
        # args (after LEVEL, OPTYPE stripped):
        #   pvpu_in_write  / pvpu_out_read:  (sram_addr, line_idx, lane_id, count)
        #   pvpu_compute :                   (in_line, out_line, has_input,
        #                                     has_output, latency, active_lanes, cycle)
        #   pvpu_config_fifo:                (in_wr, in_lane_mask, out_wr, out_active)
        #   pvpu_delay_acc:                  (mode,)
        # Lane encoding:
        #   in:  0=A-even, 1=A-odd, 2=B-even, 3=B-odd
        #   out: 0=even, 1=odd
        # All PVPU control cmds (config_fifo + delay_acc) share one row,
        # since they're both stage-boundary bookkeeping on the same control path.
        if optype in ("pvpu_config_fifo", "pvpu_delay_acc"):
            return ((2, 0, 0), "PVPU prelude")
        if optype == "pvpu_in_write" and len(args) >= 3:
            lane = args[2]
            lane_name = {0: "A-even", 1: "A-odd",
                         2: "B-even", 3: "B-odd"}.get(lane, f"L{lane}")
            return ((2, 1, lane), f"PVPU in {lane_name}")
        if optype == "pvpu_compute":
            return ((2, 2, 0), "PVPU compute")
        if optype == "pvpu_out_read" and len(args) >= 3:
            lane = args[2]
            lane_name = {0: "even", 1: "odd"}.get(lane, f"L{lane}")
            return ((2, 3, lane), f"PVPU out {lane_name}")
    elif level == "ST":
        if optype == "st_config":
            return ((3, 0, 0), "ST config")
        if optype == "st_read" and args and isinstance(args[0], (list, tuple)):
            par = args[0][0] & 1
            return ((3, 1, par), f"ST read par{par}")
        if optype == "st_write" and len(args) >= 3:
            sub = args[2]
            return ((3, 2, sub), f"ST write sub{sub}")
    elif level == "RS":
        # args (after LEVEL, OPTYPE stripped):
        #   rs_config: (num_active_rows, drain_count, capacity_per_row)
        #   rs_read:   (sram_addr, cycle)
        #   rs_write:  (sram_addr, row_id_in_fifo, cycle)
        # Single in / out port (no lane); collapse all reads into one row,
        # all writes into another.
        if optype == "rs_config":
            return ((4, 0, 0), "RS config")
        if optype == "rs_read":
            return ((4, 1, 0), "RS read")
        if optype == "rs_write":
            return ((4, 2, 0), "RS write")
    return None


def render(rows, out_path,
           tick_start: Optional[int] = None,
           tick_end: Optional[int] = None,
           group_start: Optional[int] = None,
           group_end: Optional[int] = None,
           gap_threshold: int = 2,
           gid_to_meta: Optional[dict] = None):
    """Render rows → HTML at out_path. Bounds default to the data extent.

    If `gid_to_meta` is provided (a dict mapping gid → (unit_type, run_num,
    pos_in_inst)), rows are MERGED across RunInsts of the same unit by
    (unit_type, pos): same-unit RunInsts are time-disjoint thanks to
    pipeline's same-unit seq edges, so cmds from different RunInsts on the
    same role naturally ordered along the tick axis. Boundary markers are
    drawn where run_num transitions within a merged row.

    Without meta (e.g. standalone-log path), falls back to one row per gid.
    """
    if not rows:
        with open(out_path, "w") as f:
            f.write("<!DOCTYPE html><meta charset=utf-8><body>No instructions to render.</body>")
        return

    max_tick = max(r["tick"] for r in rows)
    max_group = max(r["group"] for r in rows)
    if tick_start is None:  tick_start  = 0
    if tick_end   is None:  tick_end    = max_tick
    if group_start is None: group_start = 0
    if group_end   is None: group_end   = max_group

    in_range = [r for r in rows
                if tick_start <= r["tick"] <= tick_end
                and group_start <= r["group"] <= group_end]
    if not in_range:
        with open(out_path, "w") as f:
            f.write("<!DOCTYPE html><meta charset=utf-8><body>No instructions in range.</body>")
        return

    active_ticks = {r["tick"] for r in in_range}
    if gap_threshold and gap_threshold > 0:
        columns = build_columns(active_ticks, tick_start, tick_end, gap_threshold)
    else:
        columns = [("tick", t) for t in range(tick_start, tick_end + 1)]

    payload_cols = []
    for c in columns:
        if c[0] == "tick":
            payload_cols.append({"kind": "tick", "tick": c[1]})
        else:
            payload_cols.append({"kind": "gap", "first": c[1], "last": c[2], "length": c[3]})

    # ── Merge-row decision ──────────────────────────────────────────────────
    # When gid_to_meta is supplied (the in-process --viz path), collapse cmds
    # by SEMANTIC role inferred from cmd contents. The translator's
    # _compact_groups can drop empty per-LD/ST groups, so position-in-inst is
    # not a reliable role indicator — we look at the cmd itself instead.
    # Falls back to one-row-per-gid when meta isn't available.
    use_merge = bool(gid_to_meta)
    if use_merge:
        # Pass 1: collect every observed role
        sort_key_to_label = {}
        for r in in_range:
            rk = derive_role(r["level"], r["optype"], r["args"])
            if rk is not None:
                sort_key, label = rk
                sort_key_to_label[sort_key] = label
            else:
                # Unknown unit/optype — bucket by gid so it still appears as a row
                sk = (99, r["group"], 0)
                sort_key_to_label[sk] = f"Group {r['group']}"
        sorted_keys = sorted(sort_key_to_label.keys())
        sort_key_to_idx = {sk: i for i, sk in enumerate(sorted_keys)}
        row_labels = [sort_key_to_label[sk] for sk in sorted_keys]

        # Per-cmd role lookup
        def role_of(r):
            rk = derive_role(r["level"], r["optype"], r["args"])
            sk = rk[0] if rk is not None else (99, r["group"], 0)
            return sort_key_to_idx.get(sk)
    else:
        present_groups = sorted({r["group"] for r in in_range})
        sort_key_to_idx = {("__gid", g): i for i, g in enumerate(present_groups)}
        row_labels = [f"Group {g}" for g in present_groups]
        def role_of(r):
            return sort_key_to_idx.get(("__gid", r["group"]))

    # ── Payload rows + per-row aggregations ────────────────────────────────
    types_seen = []
    types_seen_set = set()
    payload_rows = []
    for idx, r in enumerate(in_range):
        # pingpong extraction (MM only)
        pp_read = pp_write = None
        if r["level"] == "MM":
            args = r["args"]
            if r["optype"] == "mm_read" and len(args) >= 5:
                pp_read = args[4]
            elif r["optype"] == "mm_write" and len(args) >= 5:
                pp_write = args[4]
            elif r["optype"] == "mm" and len(args) >= 2:
                pp_read = args[0]
                pp_write = args[1]

        label = f'{r["level"]}.{r["optype"]}'
        if label not in types_seen_set:
            types_seen_set.add(label)
            types_seen.append(label)

        if use_merge:
            role_idx = role_of(r)
        else:
            role_idx = role_of(r)

        payload_rows.append({
            "tick": r["tick"],
            "group": r["group"],
            "level": r["level"],
            "optype": r["optype"],
            "args": [to_jsonable(a) for a in r["args"]],
            "pp_read": pp_read,
            "pp_write": pp_write,
            "roleIdx": role_idx,
        })

    # Stable color palette by sorted label
    types_sorted = sorted(types_seen)
    label_to_color = {label: i for i, label in enumerate(types_sorted)}
    legend = [{"label": l, "colorIdx": label_to_color[l]} for l in types_sorted]
    row_color = [label_to_color[f'{r["level"]}.{r["optype"]}'] for r in payload_rows]

    # ── Build cells = (role, tick) merged occupancy ────────────────────────
    # Multiple cmds may land at the same (role, tick) when sim's check_inst
    # returns the same value (e.g. all LD configs return 0). We render ONE
    # DOM cell per (role, tick) and stash the cmd indices behind it; click
    # opens a stack-modal when N > 1, else the single-cmd modal.
    cell_groups = defaultdict(list)   # (role_idx, tick) → [in_range_idx, ...]
    for idx, pr in enumerate(payload_rows):
        if pr["roleIdx"] is None:
            continue
        cell_groups[(pr["roleIdx"], pr["tick"])].append(idx)

    # cells_payload, ordered by (role, tick) for stable rendering. JS rebuilds
    # cellMap[role_tick → cidx] from this in a single linear pass at startup.
    # Compact form: omit `label` (derivable from color via legend), and omit
    # `stack` / `boundary` when they're at their default (1 / false). For huge
    # runs this saves ~30 bytes/cell × millions of cells.
    cells_payload = []
    color_to_label = {label_to_color[l]: l for l in types_sorted}
    _ = color_to_label  # JS rebuilds via legend; kept here only for clarity
    for (role_idx, tick), indices in sorted(cell_groups.items()):
        primary = payload_rows[indices[0]]
        cell = {
            "role": role_idx,
            "tick": tick,
            "color": label_to_color[f'{primary["level"]}.{primary["optype"]}'],
        }
        if len(indices) > 1:
            cell["indices"] = indices
            cell["stack"] = len(indices)
        else:
            cell["idx"] = indices[0]    # single-cmd cells: scalar instead of [int]
        cells_payload.append(cell)

    # Per-row boundary recompute: boundary iff this cell's primary cmd's run_num
    # differs from the previous cell's primary cmd's run_num in the same row.
    cells_by_role = defaultdict(list)
    for i, c in enumerate(cells_payload):
        cells_by_role[c["role"]].append(i)
    for role_idx, idxs in cells_by_role.items():
        idxs.sort(key=lambda i: cells_payload[i]["tick"])
        if use_merge:
            prev_run = None
            for i in idxs:
                cell = cells_payload[i]
                primary_idx = cell.get("idx", None)
                if primary_idx is None:
                    primary_idx = cell["indices"][0]
                gid = payload_rows[primary_idx]["group"]
                run_num = gid_to_meta.get(gid, (None, None, None))[1]
                if prev_run is not None and run_num != prev_run:
                    cell["boundary"] = True   # only set on true; JS treats absent as false
                prev_run = run_num

    # ── Split into inline (canvas-only) vs sidecar (per-cmd args) ──
    # Inline goes directly into the HTML so the canvas can paint immediately
    # without any extra fetch. The sidecar (.rows.js) is a script that assigns
    # `window.ROWS_DATA = [...]` and gets injected on first cell-click.
    #
    # cellMap / tickToCol / roleTicks were ~30-60% of the previous monolithic
    # data.js. JS rebuilds them in a single linear pass over `cells` and
    # `columns` at startup — much cheaper than parsing them out of JSON.
    inline_payload = {
        "cells": cells_payload,
        "columns": payload_cols,
        "tickStart": tick_start, "tickEnd": tick_end,
        "roleLabels": row_labels,
        "legend": legend,
        "rowColor": row_color,
        "merged": use_merge,
        "cmdCount": len(payload_rows),
    }

    # Slim per-cmd payload: drop fields the renderer regenerates client-side
    # (raw is just a printable form; params come from schemas + args).
    for r in payload_rows:
        r.pop("raw", None)
        r.pop("params", None)
        r.pop("boundary", None)
        if (r.get("level") in ("LD", "ST")
                and r.get("optype") in ("ld_config", "st_config")
                and r.get("args")
                and isinstance(r["args"][0], dict)):
            wr = r["args"][0]
            r["args"] = [{
                "__summary__": f"writes_required: {len(wr)} lines, total {sum(wr.values())}",
                "n_lines": len(wr),
                "total_writes": int(sum(wr.values())),
            }]
        elif (r.get("level") == "PVPU"
                and r.get("optype") == "pvpu_config_fifo"
                and r.get("args") and len(r["args"]) >= 4):
            in_wr = r["args"][0] if isinstance(r["args"][0], dict) else None
            in_mask = r["args"][1]
            out_wr = r["args"][2] if isinstance(r["args"][2], dict) else None
            out_active = r["args"][3]
            in_summary = (f"{len(in_wr)} lines, total {sum(in_wr.values())}"
                          if in_wr is not None else "-")
            out_summary = (f"{len(out_wr)} lines, total {sum(out_wr.values())}"
                           if out_wr is not None else "(no output)")
            r["args"] = [
                {"__summary__": f"in: {in_summary}",
                 "n_lines": len(in_wr) if in_wr else 0,
                 "total_writes": int(sum(in_wr.values())) if in_wr else 0},
                in_mask,
                {"__summary__": f"out: {out_summary}",
                 "n_lines": len(out_wr) if out_wr else 0,
                 "total_writes": int(sum(out_wr.values())) if out_wr else 0},
                out_active,
            ]

    # Schemas pushed to client so it can rebuild named params on click without
    # storing per-cmd `params` blobs in the rows payload.
    inline_payload["schemas"] = {f"{lvl}.{op}": names for (lvl, op), names in SCHEMAS.items()}
    inline_payload["nestedExpand"] = {f"{lvl}.{op}": d for (lvl, op), d in NESTED_EXPAND.items()}

    from pathlib import Path
    out_path_p = Path(out_path)
    rows_basename = out_path_p.stem + ".rows.js"
    rows_path = out_path_p.parent / rows_basename

    inline_json = json.dumps(inline_payload, default=_json_default)
    with open(rows_path, "w") as f:
        f.write("window.ROWS_DATA = ")
        json.dump(payload_rows, f, default=_json_default)
        f.write(";\n")

    html = (HTML_TEMPLATE
            .replace("__INLINE_DATA__", inline_json)
            .replace("__ROWS_SRC__", rows_basename))
    with open(out_path, "w") as f:
        f.write(html)
    print(f"HTML saved to {out_path}", file=sys.stderr)
    print(f"  inline:  {len(inline_json) // 1024} KB ({len(cells_payload)} cells)", file=sys.stderr)
    print(f"  sidecar: {rows_basename}  ({rows_path.stat().st_size // 1024} KB, {len(payload_rows)} rows)",
          file=sys.stderr)


def _json_default(o):
    # Catch numpy scalars / anything with .item() so we don't need to import numpy
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _format_raw(r):
    return (f'(LEVEL.{r["level"]}, OPTYPE.{r["optype"]}, '
            + ", ".join(repr(a) for a in r["args"]) + ")")


# ── CLI ────────────────────────────────────────────────────────────────────

def _main(argv=None):
    p = argparse.ArgumentParser(description="Visualize lpu_sim issue log")
    p.add_argument("log", nargs="?", default="test.log")
    p.add_argument("--tick-start", type=int, default=None)
    p.add_argument("--tick-end", type=int, default=None)
    p.add_argument("--group-start", type=int, default=None)
    p.add_argument("--group-end", type=int, default=None)
    p.add_argument("--html", metavar="OUT", help="Write interactive HTML to this path")
    p.add_argument("--no-text", action="store_true", help="Skip text rendering")
    p.add_argument("--gap-threshold", type=int, default=2,
                   help="Collapse runs of empty ticks with length >= this. Default: 2")
    args = p.parse_args(argv)

    rows, max_tick, max_group = parse_verbose_log(args.log)
    if not rows:
        print("No instructions parsed.", file=sys.stderr)
        return

    tick_start  = args.tick_start  if args.tick_start  is not None else 0
    tick_end    = args.tick_end    if args.tick_end    is not None else max_tick
    group_start = args.group_start if args.group_start is not None else 0
    group_end   = args.group_end   if args.group_end   is not None else max_group

    if not args.no_text:
        in_range = [r for r in rows
                    if tick_start <= r["tick"] <= tick_end
                    and group_start <= r["group"] <= group_end]
        active_ticks = {r["tick"] for r in in_range}
        cols = (build_columns(active_ticks, tick_start, tick_end, args.gap_threshold)
                if args.gap_threshold and args.gap_threshold > 0
                else [("tick", t) for t in range(tick_start, tick_end + 1)])
        groups = list(range(group_start, group_end + 1))
        render_text(in_range, cols, groups)

    if args.html:
        render(rows, args.html,
               tick_start=tick_start, tick_end=tick_end,
               group_start=group_start, group_end=group_end,
               gap_threshold=args.gap_threshold)


if __name__ == "__main__":
    _main()
