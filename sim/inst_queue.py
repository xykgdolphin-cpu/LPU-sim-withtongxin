from tools import *
from collections import deque, defaultdict

class inst_group:
    def __init__(self, id, pre_group, command_queue = []):
        self.id = id
        self.pre_group = pre_group
        self.queue = deque(command_queue)

    def is_empty(self):
        return not self.queue

    def get_inst(self):
        assert not self.is_empty()
        return self.queue[0]

    def issue_inst(self):
        assert not self.is_empty()
        self.queue.popleft()


class inst_queue:
    """
    Incrementally-maintained ready set.

    Invariant: gid ∈ _ready  ⟺  gid ∈ groups  ∧  _pre_remaining[gid] == ∅

    Mutated only at:
      add_group         — initialize gid's _pre_remaining; insert into _ready
                          if no unmet predecessors
      clear_empty_group — for each successor h of the cleared gid,
                          discard gid from h._pre_remaining; promote h to
                          _ready if it just dropped to ∅
    issue_inst does not affect issuability and stays O(1).

    Assumption: add_group is called for every group before the first
    clear_empty_group, in an order where each group's pre_group has already
    been added (sim.py + pipeline.build_sim_commands satisfy this).
    """

    def __init__(self):
        self.groups = {}
        self.barrier_count = {}
        self._pre_remaining = {}
        self._successors = defaultdict(set)
        self._ready = set()

    def add_group(self, id, pre_group, command_queue = []):
        assert id not in self.groups
        self.groups[id] = inst_group(id, pre_group, command_queue)
        unmet = {p for p in pre_group if p in self.groups and p != id}
        self._pre_remaining[id] = unmet
        for p in unmet:
            self._successors[p].add(id)
        if not unmet:
            self._ready.add(id)

    def get_inst(self):
        inst_list = []
        for group in sorted(self._ready):
            ig = self.groups.get(group)
            if ig is None or ig.is_empty():
                continue
            inst = ig.get_inst()
            if inst[0] == LEVEL.BARRIER:
                _, dependencies = inst
                can_issue = True
                for inst_group_id, inst_id in dependencies.items():
                    if (inst_group_id not in self.barrier_count
                            or self.barrier_count[inst_group_id] < inst_id):
                        can_issue = False
                        break
                if can_issue:
                    ig.issue_inst()
                    inst = ig.get_inst()
                    inst_list.append((group, inst))
            else:
                inst_list.append((group, inst))
        return inst_list

    def issue_inst(self, group_id):
        self.groups[group_id].issue_inst()
        if group_id not in self.barrier_count:
            self.barrier_count[group_id] = 0
        else:
            self.barrier_count[group_id] += 1

    def clear_empty_group(self, group_id):
        if not self.groups[group_id].is_empty():
            return
        self.groups.pop(group_id)
        self._ready.discard(group_id)
        self._pre_remaining.pop(group_id, None)
        for h in self._successors.pop(group_id, ()):
            unmet_h = self._pre_remaining.get(h)
            if unmet_h is None:
                continue
            unmet_h.discard(group_id)
            if not unmet_h and h in self.groups:
                self._ready.add(h)

    def check_empty(self):
        return len(self.groups) == 0
