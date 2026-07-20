from tools import *
from sim.hw_system import *
from sim.inst_queue import *
import tqdm
import pickle as pkl
import time
from math import inf
from collections import defaultdict
import numpy as np

tqdm_copy = tqdm.tqdm # store it if you want to use it later

def tqdm_replacement(iterable_object,*args,**kwargs):
    return iterable_object


class _SimProfiler:
    """Lightweight named-segment profiler for sim() main loop.

    Calling `start(name)` auto-stops the previous segment; `stop()` ends the
    current one. `report()` prints time + count per segment, sorted by time.
    Designed for serial segments (no nesting). Negligible overhead per call
    when disabled; ~hundreds of ns per start() when enabled.
    """
    __slots__ = ("totals", "counts", "_t", "_name", "extras")

    def __init__(self):
        self.totals = defaultdict(float)
        self.counts = defaultdict(int)
        self.extras = defaultdict(float)  # arbitrary numeric counters
        self._t = 0.0
        self._name = None

    def start(self, name):
        now = time.perf_counter()
        if self._name is not None:
            self.totals[self._name] += now - self._t
            self.counts[self._name] += 1
        self._name = name
        self._t = now

    def stop(self):
        if self._name is not None:
            self.totals[self._name] += time.perf_counter() - self._t
            self.counts[self._name] += 1
            self._name = None

    def add(self, key, val):
        self.extras[key] += val

    def update_max(self, key, val):
        if val > self.extras[key]:
            self.extras[key] = val

    def report(self):
        total = sum(self.totals.values()) or 1e-9
        print(f"\n[sim profile] total measured: {total:.3f}s")
        rows = sorted(self.totals.items(), key=lambda kv: -kv[1])
        for name, t in rows:
            n = self.counts[name]
            per = t / n * 1e6 if n else 0.0
            print(f"  {name:20s}  {t:7.3f}s  {100*t/total:5.1f}%   "
                  f"calls={n:>8d}   per_call={per:7.2f}us")
        if self.extras:
            extras = dict(self.extras)
            it = extras.get("issuable_iters", 0)
            tot = extras.get("issuable_total", 0)
            if it:
                extras["issuable_avg"] = tot / it
            print(f"[sim profile] counters:")
            for k, v in sorted(extras.items()):
                print(f"  {k:20s}  {v}")


def sim(commands, silent=False, filename=None, sim_verify = False, use_tqdm = True,
        profile=False, viz_records=None):
    

    # TODO: 维护整体指令组 issue 情况，实现 barrier 指令

    # if you want to disable tqdm in the framework, you can use the following code

    if not silent: assert use_tqdm
    if not use_tqdm:
        tqdm.tqdm = tqdm_replacement
    else:
        tqdm.tqdm = tqdm_copy

    # create HW
    real_ch = SimConfig.ch
    # NOTE: speedup the simulation, but turn off when comparing to Samsung's Simulator
    if not sim_verify:
        SimConfig.ch = 1

    np_bankstate = np.zeros((SimConfig.ch, SimConfig.ra, SimConfig.de, SimConfig.bg*SimConfig.ba, 4), dtype=np.int64)
    de_state_num = 1 + 1 + max(SimConfig.de_pu) # bus, buffer, pu
    ra_state_num = SimConfig.de + 1 + SimConfig.ra_pu # bus, buffer, pu
    ch_state_num = 0 # bus, buffer, pu
    sys_state_num = SimConfig.ch
    resource_state = np.zeros(sys_state_num + SimConfig.ch * (ch_state_num + SimConfig.ra * (ra_state_num + (SimConfig.de * de_state_num))), dtype=np.int64)
    HW = HW_system(np_bankstate, resource_state)

    # create inst queue
    queue = inst_queue()

    total_cmd = 0

    if filename is not None:
        commands = []
        with open(filename, 'rb') as f:
            commands = pkl.load(f)

    for cmd in commands:
        queue.add_group(cmd[0], cmd[1], cmd[2])
        total_cmd += len(cmd[2])
    
    global_tick = 0
    issue_cmd = None
    issue_group = None

    prof = _SimProfiler() if profile else None
    _NOLEVELS = {LEVEL.DE, LEVEL.RA, LEVEL.CH, LEVEL.SYS}
    # use tqdm to show progress
    for _ in tqdm.tqdm(range(total_cmd+1), leave=False, desc="Simulation"):
    # for _ in range(total_cmd+1):
    # while not queue.check_empty():
        if issue_cmd is not None: # skip the first cycle
            if prof: prof.start("issue")
        # 1. update states
            # 检查bankstate是否溢出
            if np.any(np_bankstate < 0):
                raise ValueError("bankstate出现负值溢出，请增加延迟表示范围")
        # 2. issue command (覆盖指令涉及部分的 states)
            # queue
            queue.issue_inst(issue_group)
            queue.clear_empty_group(issue_group)
            # hardware
            if not silent:
                tqdm.tqdm.write(f"tick: {add_tick}, group: {issue_group}, cmd: {issue_cmd}")
            HW.issue_inst(issue_cmd, issue_group)
            if viz_records is not None:
                viz_records.append({"tick": add_tick, "group": issue_group, "cmd": issue_cmd})
            # log
            issue_cmd = None
            issue_group = None
            if prof: prof.stop()
        # add_tick = inf
        # 3. find next command to issue
        if prof: prof.start("get_inst")
        issuable_cmd = queue.get_inst()
        if prof:
            n_issuable = len(issuable_cmd)
            prof.add("issuable_total", n_issuable)
            prof.add("issuable_iters", 1)
            prof.update_max("issuable_max", n_issuable)
        # choose 1 cmd to issue, TODO: try different strategies
        # INSERT_YOUR_CODE
        # 收集所有可下发指令的 (tmp_issue_lat, group_id, inst_tmp)，并排序
        if prof: prof.start("check_inst")
        issue_latencies = []
        for tmp in issuable_cmd:
            group_id, inst_tmp = tmp
            tmp_issue_lat = HW.check_inst(inst_tmp, group_id)
            issue_latencies.append((tmp_issue_lat, group_id, inst_tmp))
        # 按 tmp_issue_lat 排序
        if prof: prof.start("sort")
        issue_latencies.sort(key=lambda x: x[0])
        if prof: prof.start("check_win")
        for tmp_issue_lat, group_id, inst_tmp in issue_latencies:
            # NOTE: check win：引入竞争关系
            if inst_tmp[0] in _NOLEVELS or HW.check_win(inst_tmp, group_id):
                add_tick = tmp_issue_lat
                issue_cmd = inst_tmp
                issue_group = group_id
                break
        if prof: prof.stop()

    # TODO: how to get final latency?
    #   把资源状态里的最大值加到全局时钟上
    global_tick = max(HW.get_latency(), np.max(resource_state))

    # Drain invariants: every FIFO must be empty at end of sim. A non-zero
    # occupancy means some translator emitted dangling writes/reads — bug.
    if HW.ld_fifo.occupancy():
        raise RuntimeError(f'ld_fifo not drained: occupancy={HW.ld_fifo.occupancy()}')
    if HW.st_fifo.occupancy():
        raise RuntimeError(f'st_fifo not drained: occupancy={HW.st_fifo.occupancy()}')
    if HW.pvpu_input_fifo.occupancy():
        raise RuntimeError(
            f'pvpu_input_fifo not drained: occupancy={HW.pvpu_input_fifo.occupancy()}')
    if HW.pvpu_output_fifo.occupancy():
        raise RuntimeError(
            f'pvpu_output_fifo not drained: occupancy={HW.pvpu_output_fifo.occupancy()}')
    if HW.rs_fifo.occupancy():
        raise RuntimeError(
            f'rs_fifo not drained: occupancy={HW.rs_fifo.occupancy()}')

    SimConfig.ch = real_ch
    if prof:
        prof.report()
    return global_tick