"""Per-LPU-instruction-type translators.

Each submodule implements the same contract:

    translate(inst, group_id_base, cross_lpu_pre_groups)
        -> (sim_groups, group_ids, next_group_id_base)

Where:
    inst                  : RunInst (from lpu_dep_viz.parse_log)
    group_id_base         : int, first group_id to allocate
    cross_lpu_pre_groups  : list[int], predecessor LPU-inst group_ids to append
                            to every emitted group's pre_group list

    sim_groups            : list of (group_id, pre_group, cmd_list) tuples
                            ready to be passed to sim.sim(). pre_group already
                            contains the cross-LPU ids plus any intra-inst
                            group-level dependencies.
    group_ids             : list[int], the ids allocated by this call
    next_group_id_base    : int, pass this as group_id_base to the next call
"""
