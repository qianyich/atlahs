"""Resolve parallelism roles (TP / DP / PP / EP / CP / EMB) for each NCCL
communicator captured in Comm_Info, by joining against the rank-set lines that
Megatron-core / NeMo emit to stdout during `initialize_model_parallel(...)`.

The training job's stdout is captured by SLURM into a `.out` file (e.g.
`log-AICE-...0_0.out`) that lives next to the trace.  Megatron prints lines
like:

    All tensor model parallel group ranks: [[0, 1, 2, 3], [4, 5, 6, 7], ...]
    All data parallel group ranks with context parallel combined: [[...], ...]
    All pipeline model parallel group ranks: [[0], [1], ...]
    All embedding group ranks: [[0], [1], ...]
    All expert parallel group ranks: [[...], ...]
    All context parallel group ranks: [[...], ...]

Each rank-set is the canonical membership of one parallelism axis.  An NCCL
communicator created by `torch.distributed.new_group(ranks)` for that axis
will have exactly the same rank set; we match on that set and label the
communicator with the role.

The output is a single combined sidecar `parallelism_metadata.json` that
covers everything htsim or any other consumer needs: rank<->host/gpu/nic
mapping, parallelism groups parsed from the .out file, and the resolved
comm_index -> role table.
"""

from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

# Regexes for the canonical Megatron / NeMo rank-set print lines.  Matching the
# `All <X> group ranks: [[...], ...]` form (which enumerates every group) is
# more reliable than the per-rank `Rank 0 has ...` lines.  We also accept the
# DP-with-CP-combined variant since that's what NeMo prints when CP > 1.
_GROUP_PATTERNS: "OrderedDict[str, re.Pattern[str]]" = OrderedDict(
    [
        # Order matters: the first regex to match a role wins.  TP is
        # checked first because Megatron prints it first in standard configs.
        ("TP", re.compile(r"All tensor model parallel group ranks\s*:\s*(\[\[.*?\]\])")),
        # Prefer the "DP with CP combined" line if present (NeMo with CP>1);
        # otherwise fall back to the plain DP line.
        (
            "DP",
            re.compile(
                r"All data parallel group ranks with context parallel combined\s*:\s*(\[\[.*?\]\])"
            ),
        ),
        ("DP_PLAIN", re.compile(r"All data parallel group ranks\s*:\s*(\[\[.*?\]\])")),
        ("PP", re.compile(r"All pipeline model parallel group ranks\s*:\s*(\[\[.*?\]\])")),
        ("EP", re.compile(r"All expert (?:model )?parallel group ranks\s*:\s*(\[\[.*?\]\])")),
        ("CP", re.compile(r"All context parallel group ranks\s*:\s*(\[\[.*?\]\])")),
        ("EMB", re.compile(r"All embedding group ranks\s*:\s*(\[\[.*?\]\])")),
        # Megatron also prints `All model parallel group ranks` (= TP * PP);
        # captured under MP for completeness, but it usually equals TP when
        # PP=1 and is rarely the right label.
        ("MP", re.compile(r"All model parallel group ranks\s*:\s*(\[\[.*?\]\])")),
    ]
)


def _parse_rank_set_list(s: str) -> List[List[int]]:
    """Parse a `[[0,1,2,3],[4,5,6,7]]` literal into a list of rank lists."""
    # The strings Megatron prints are valid Python literals, but use json for
    # a hard fail rather than a silent eval.
    return json.loads(s.replace(" ", ""))


def parse_nemo_log(out_file_path: str) -> Dict[str, List[List[int]]]:
    """Extract parallelism rank-sets from a Megatron / NeMo SLURM .out file.

    Returns a dict keyed by role ("TP", "DP", "PP", "EP", "CP", "EMB") whose
    values are lists-of-rank-lists.  Roles that aren't found in the log
    (e.g. EP when EP=1) are simply absent.
    """
    if not os.path.exists(out_file_path):
        raise FileNotFoundError(f"NeMo log not found: {out_file_path}")

    found: Dict[str, List[List[int]]] = {}
    with open(out_file_path, "r", errors="replace") as fh:
        text = fh.read()

    for role, pattern in _GROUP_PATTERNS.items():
        m = pattern.search(text)
        if m is None:
            continue
        try:
            groups = _parse_rank_set_list(m.group(1))
        except json.JSONDecodeError:
            continue
        # Prefer the CP-combined DP line over the plain one.
        canonical_role = "DP" if role == "DP_PLAIN" else role
        if canonical_role == "DP" and "DP" in found:
            continue
        found[canonical_role] = groups

    return found


def _commid_rank_set(comm_entry: dict) -> frozenset:
    """Return the frozenset of int ranks belonging to a single comm_info entry."""
    return frozenset(int(r) for r in comm_entry.get("rank_To_rankInfo", {}).keys())


def resolve_comm_roles(
    comm_info: dict,
    parallelism_groups: Dict[str, List[List[int]]],
) -> Dict[str, str]:
    """Map each commId to a parallelism role string.

    Algorithm:
      1.  For each commId, take the rank set (members of that NCCL comm).
      2.  Iterate roles in a fixed priority order (TP, EP, CP, PP, DP, EMB, MP);
          for each role, check whether that rank set equals one of the role's
          rank-set lists from the .out file.  First match wins.
      3.  If multiple roles' lists contain the same rank set (this happens when
          two parallelism axes coincide, e.g. TP=EP=4 in Grok-314B), the role
          listed first in `priority` wins.  TP is preferred over EP because
          Megatron initializes TP first; if that's wrong for a given
          workload the caller can post-process using comm_index ordering.

    Returns dict {commId: role}.  Comms whose rank-set doesn't match any
    role get role "UNKNOWN".
    """
    priority = ["TP", "EP", "CP", "PP", "DP", "EMB", "MP"]
    role_to_sets: Dict[str, List[frozenset]] = {
        role: [frozenset(g) for g in parallelism_groups[role]]
        for role in priority
        if role in parallelism_groups
    }

    out: Dict[str, str] = {}
    for commId, entry in comm_info.items():
        rs = _commid_rank_set(entry)
        if not rs:
            out[commId] = "UNKNOWN"
            continue
        matched: Optional[str] = None
        for role in priority:
            if role not in role_to_sets:
                continue
            if rs in role_to_sets[role]:
                matched = role
                break
        out[commId] = matched if matched is not None else "UNKNOWN"
    return out


def _build_rank_layout(comm_info: dict) -> Tuple[Dict[int, dict], Dict[str, int]]:
    """Invert comm_info[*].rank_To_rankInfo to get global_rank <-> (goal_rank, gpuId, host)."""
    rank_to_layout: Dict[int, dict] = {}
    layout_to_rank: Dict[str, int] = {}
    for entry in comm_info.values():
        for rank_str, info in entry.get("rank_To_rankInfo", {}).items():
            rank = int(rank_str)
            if rank in rank_to_layout:
                continue
            layout = {
                "goal_rank": int(info["goal_rank"]),
                "gpuId": int(info["gpuId"]),
                "host_name": info["host_name"],
            }
            rank_to_layout[rank] = layout
            # Composite key "goal_rank:gpuId" so JSON keys stay strings.
            layout_to_rank[f"{layout['goal_rank']}:{layout['gpuId']}"] = rank
    return rank_to_layout, layout_to_rank


def build_parallelism_metadata(
    comm_info: dict,
    parallelism_groups: Dict[str, List[List[int]]],
    comm_to_role: Dict[str, str],
) -> dict:
    """Assemble the combined sidecar dict.

    Schema:
        {
          "rank_to_layout":  {"<rank>": {"goal_rank": int, "gpuId": int, "host_name": str}},
          "layout_to_rank":  {"<goal_rank>:<gpuId>": <rank>},
          "parallelism_groups": {"TP": [[...], ...], "DP": [[...], ...], ...},
          "comm_to_role":   {"<commId>": "TP" | "DP" | ... | "UNKNOWN"},
          "comm_index_to_role": {"<comm_index>": "TP" | ...},
        }

    `comm_index_to_role` is derived from `comm_to_role` and is what htsim's
    flow-tagging path uses (since the GOAL tag's last 2 digits are
    comm_index, not commId).
    """
    rank_to_layout, layout_to_rank = _build_rank_layout(comm_info)

    comm_index_to_role: Dict[str, str] = {}
    for commId, role in comm_to_role.items():
        idx = comm_info[commId].get("comm_index")
        if idx is None:
            continue
        comm_index_to_role[str(int(idx))] = role

    return {
        "rank_to_layout": {str(r): l for r, l in rank_to_layout.items()},
        "layout_to_rank": layout_to_rank,
        "parallelism_groups": {role: groups for role, groups in parallelism_groups.items()},
        "comm_to_role": comm_to_role,
        "comm_index_to_role": comm_index_to_role,
    }


def write_parallelism_metadata(
    output_path: str,
    comm_info: dict,
    nemo_log_path: str,
) -> dict:
    """Top-level entry point: parse the .out, resolve roles, write sidecar.

    Returns the metadata dict (also written to `output_path`).
    """
    parallelism_groups = parse_nemo_log(nemo_log_path)
    comm_to_role = resolve_comm_roles(comm_info, parallelism_groups)
    metadata = build_parallelism_metadata(comm_info, parallelism_groups, comm_to_role)
    with open(output_path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    return metadata
