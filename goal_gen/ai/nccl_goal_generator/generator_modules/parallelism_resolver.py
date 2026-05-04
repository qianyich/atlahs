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
# NCCL prints every INFO line prefixed with `<hostname>:<pid>:<tid> [<gpu>]`
# regardless of workload (it's emitted from libnccl, not the framework).  We
# match that prefix to extract a definitive global_rank -> hostname map: the
# `[<gpu>]` index is the local rank within the host, and the order in which
# distinct hosts first appear establishes goal_rank ordering.  Counting
# distinct hostnames yields the physical host count.
#
# Hostname pattern is permissive on the prefix to support different cluster
# naming schemes (alphanumeric, hyphens, dots are common); the pid:tid
# colon-separated suffix anchors it so we don't accidentally match unrelated
# log preambles.
_NCCL_PREFIX_RE = re.compile(
    r"^(?P<host>[A-Za-z0-9][A-Za-z0-9.\-_]*):\d+:\d+\s+\[(?P<gpu>\d+)\]\s+NCCL\s+INFO"
)


def parse_hosts_from_log(
    out_file_path: str, min_occurrences: int = 50
) -> Tuple[Dict[int, str], List[str]]:
    """Build (rank -> hostname) and a stable list of distinct hostnames.

    Mirrors what `comm_info` would carry if we'd run the full nsys pipeline:
    each NCCL global rank's hostname (from libnccl's own NVTX/INFO prints)
    plus the GPU index local to that host.  Output is two parts:

      rank_to_host: {global_rank: hostname}
      hosts:        [hostname, ...]   # ordered by first-seen, used to
                                      # define goal_rank = hosts.index(host)

    SLURM-captured stdout often interleaves writes from concurrent processes,
    splicing two NCCL INFO lines into one.  That produces garbage hostnames
    like `ATL21011ATL210116430102`.  We defend with two filters:
      (1) require >= `min_occurrences` log lines per (hostname, local_gpu)
          combo - real ranks emit thousands of NCCL INFO lines, splice-
          generated garbage typically appears 1-5 times.
      (2) require each kept hostname to expose a contiguous local-GPU range
          starting at 0 (i.e. {0, 1, ..., L-1}).  Real hosts always do;
          garbage typically has stray indices like {1} or {2, 5}.
    """
    if not os.path.exists(out_file_path):
        raise FileNotFoundError(f"NeMo log not found: {out_file_path}")

    # Count NCCL INFO occurrences per (hostname, local_gpu).
    counts: Dict[Tuple[str, int], int] = {}
    first_seen: Dict[str, int] = {}
    with open(out_file_path, "r", errors="replace") as fh:
        for line_no, line in enumerate(fh):
            m = _NCCL_PREFIX_RE.match(line)
            if m is None:
                continue
            host = m.group("host")
            local_gpu = int(m.group("gpu"))
            counts[(host, local_gpu)] = counts.get((host, local_gpu), 0) + 1
            first_seen.setdefault(host, line_no)

    # Filter (1): drop low-occurrence (host, gpu) pairs.
    kept_pairs: Dict[str, set] = {}
    for (host, gpu), cnt in counts.items():
        if cnt < min_occurrences:
            continue
        kept_pairs.setdefault(host, set()).add(gpu)

    # Filter (2): require contiguous local-GPU range starting at 0.
    valid_hosts: List[str] = []
    for host in sorted(kept_pairs.keys(), key=lambda h: first_seen[h]):
        gpus = kept_pairs[host]
        if 0 not in gpus:
            continue
        if gpus != set(range(max(gpus) + 1)):
            continue
        valid_hosts.append(host)

    if not valid_hosts:
        return {}, []

    # Determine GPUs-per-host from the kept set; warn (silently here, the
    # caller logs) if hosts disagree.  Use the max so undersized hosts still
    # get correct mappings for the GPUs they do expose.
    max_local = max(max(kept_pairs[h]) for h in valid_hosts) + 1

    # Assign global ranks contiguously: rank = host_index * max_local + gpu.
    # Mirrors the standard torchrun / NeMo launcher convention.
    rank_to_host: Dict[int, str] = {}
    for host_index, host in enumerate(valid_hosts):
        for gpu in sorted(kept_pairs[host]):
            rank_to_host[host_index * max_local + gpu] = host

    return rank_to_host, valid_hosts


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
      3.  If the rank set doesn't equal any single role group (which happens
          for v2-style traces where one comm_index is reused across all
          sub-groups of the same role - the union becomes {0..N-1} for every
          role), fall back to pair-containment matching: every observed
          (a,b) pair must fit inside some sub-group of the role.  Roles where
          this holds get the label.  Same priority order breaks ties.
      4.  If multiple roles' lists contain the same rank set (this happens when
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

    def _pairs_fit_role(pairs: List[List[int]], groups: List[frozenset]) -> bool:
        """True iff every (a,b) pair lives inside at least one group."""
        if not pairs:
            return False
        for a, b in pairs:
            if not any(a in g and b in g for g in groups):
                return False
        return True

    out: Dict[str, str] = {}
    for commId, entry in comm_info.items():
        rs = _commid_rank_set(entry)
        if not rs:
            out[commId] = "UNKNOWN"
            continue

        # Step 1: exact rank-set match (works for v1 generators).
        matched: Optional[str] = None
        for role in priority:
            if role not in role_to_sets:
                continue
            if rs in role_to_sets[role]:
                matched = role
                break

        # Step 2: pair-containment fallback (works for v2 generators where
        # one comm_index covers every sub-group of a role).
        if matched is None and entry.get("_observed_pairs"):
            pairs = entry["_observed_pairs"]
            for role in priority:
                if role not in role_to_sets:
                    continue
                if _pairs_fit_role(pairs, role_to_sets[role]):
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


def attach_hosts_to_metadata(
    metadata: dict,
    rank_to_host: Dict[int, str],
    hosts: List[str],
) -> dict:
    """Overlay real (rank -> hostname) info onto a metadata dict.

    The goal-file-only path produces placeholder host names like
    "goal_rank_<N>".  When the SLURM .out file is available we can recover
    the real hostnames from NCCL's INFO prefixes; this function patches
    them in alongside derived `num_hosts` / `gpus_per_host` summary fields
    that consumers (htsim) use to filter intra-host flows.
    """
    if not hosts:
        return metadata

    # Update rank_to_layout entries for ranks we have real hosts for.
    for rank, host in rank_to_host.items():
        key = str(rank)
        if key not in metadata.get("rank_to_layout", {}):
            metadata.setdefault("rank_to_layout", {})[key] = {
                "goal_rank": rank,
                "gpuId": 0,
                "host_name": host,
            }
        else:
            metadata["rank_to_layout"][key]["host_name"] = host

    # Top-level summary so consumers don't have to redo the count.
    gpus_per_host: Dict[str, int] = {}
    for h in rank_to_host.values():
        gpus_per_host[h] = gpus_per_host.get(h, 0) + 1
    distinct_gpu_counts = set(gpus_per_host.values())
    metadata["num_hosts"] = len(hosts)
    metadata["hosts"] = hosts
    metadata["gpus_per_host"] = (
        next(iter(distinct_gpu_counts)) if len(distinct_gpu_counts) == 1 else -1
    )
    metadata["rank_to_host"] = {str(r): h for r, h in rank_to_host.items()}

    return metadata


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


# ---------------------------------------------------------------------------
# Goal-file-only fallback path
# ---------------------------------------------------------------------------
#
# `write_parallelism_metadata` requires a populated `comm_info` dict, which
# normally comes from `nsys_events.py` parsing the SQLite-exported nsys
# reports.  When you only have access to a finished GOAL artifact (e.g. the
# pre-built `grok.goal` published on storage2.spcl.ethz.ch and don't want to
# re-run the full nsys -> sqlite pipeline locally), we can recover *enough*
# structure to label communicators by reading the .goal text file directly.
#
# Each `send`/`recv` line in the .goal carries a numeric `tag` whose decimal
# digits pack several fields, including `comm_index`.  Two known layouts
# observed in the wild:
#
#   v1 (nccl_goal_generator/inter_node_dependency.py):
#     tag = <send_index><channel:02><seq:04><event_type:1><comm_index:02>
#     -> comm_index lives in the LAST 2 digits, recovered as `tag % 100`.
#
#   v2 (nccl_generator_v2, used to generate the public Grok-314B trace):
#     tag = <comm_index:02>...
#     -> comm_index lives in the FIRST 2 digits of a zero-padded 9-char tag.
#     We detect this empirically by checking whether the prefix vocabulary is
#     small (<= ~16, matching the number of expected NCCL communicators).
#
# We expose both as explicit modes via the CLI; auto-detection picks the
# smaller-vocabulary position to minimize the chance of false matches.
#
# Aggregation: the `to <peer_rank>` / `from <peer_rank>` field plus the
# enclosing `rank N` block give us the rank pair.  Aggregating those pairs
# per comm_index rebuilds a synthetic comm_info shaped just like the real
# one - enough to feed `resolve_comm_roles`.
#
# Caveat: this is goal-rank granularity (the GOAL file's "rank N { ... }"
# blocks).  If --unique-nic was used during generation, those goal-ranks are
# already per-GPU and the rank-set match against the .out works directly.
# Otherwise (one rank per host, multiple GPUs collapsed) the rank sets are
# coarser and may match multiple .out group definitions; the priority order
# in resolve_comm_roles still produces a deterministic answer.

_GOAL_RANK_HEADER_RE = re.compile(r"^\s*rank\s+(\d+)\s*\{")
_GOAL_SEND_RECV_RE = re.compile(
    r"\b(?P<verb>send|recv)\b[^\n]*?\b(?:to|from)\s+(?P<peer>\d+)[^\n]*?\btag\s+(?P<tag>-?\d+)"
)


def _extract_comm_index(tag_str: str, position: str) -> int:
    """Return comm_index from a tag string, handling both layouts.

    `position` is one of:
      "suffix"  - last 2 decimal digits of the (numeric) tag value (v1)
      "prefix"  - first 2 chars of the zero-padded tag string (v2)
    """
    if position == "suffix":
        return int(tag_str) % 100
    if position == "prefix":
        return int(tag_str[:2]) if len(tag_str) >= 2 else int(tag_str)
    raise ValueError(f"unsupported comm_index position: {position!r}")


def comm_info_from_goal(
    goal_file_path: str, position: str = "auto"
) -> Tuple[dict, str]:
    """Reconstruct a minimal comm_info-shaped dict from a .goal text file.

    Walks every `rank <N> { ... }` block, scans `send`/`recv` lines for tag
    and peer rank, and groups them by comm_index.  The result is shaped
    identically to the real comm_info entries that `resolve_comm_roles`
    expects - synthetic commIds, dense `comm_index`, and `rank_To_rankInfo`
    populated with the union of (rank, peer_rank) seen on lines whose tag
    maps to that comm_index.

    `position` selects which 2 digits of the tag carry comm_index:
      "suffix" - last 2 decimal digits of int(tag)               (v1)
      "prefix" - first 2 characters of the zero-padded tag       (v2)
      "auto"   - try both and pick the one with the smaller distinct
                 comm_index vocabulary (real comms <= 16 in typical configs)

    Returns (comm_info, chosen_position).  `chosen_position` is the
    concrete value ("suffix" or "prefix") that was actually used; the
    sidecar consumer must mirror it.
    """
    if not os.path.exists(goal_file_path):
        raise FileNotFoundError(f"GOAL file not found: {goal_file_path}")

    # First pass: collect (current_rank, peer, tag_str) triples without
    # interpreting comm_index, so we can re-bucket cheaply if `position` is
    # "auto".
    triples: List[Tuple[int, int, str]] = []
    current_rank: Optional[int] = None
    with open(goal_file_path, "r", errors="replace") as fh:
        for line in fh:
            header = _GOAL_RANK_HEADER_RE.match(line)
            if header is not None:
                current_rank = int(header.group(1))
                continue
            if current_rank is None:
                continue
            m = _GOAL_SEND_RECV_RE.search(line)
            if m is None:
                continue
            tag_str = m.group("tag")
            if tag_str.startswith("-"):
                continue
            triples.append((current_rank, int(m.group("peer")), tag_str))

    # We track *both* the rank set and the set of unordered (a,b) pairs per
    # comm_index.  v1 generators put one ncclComm per comm_index, so the
    # rank set is enough to match against an .out group.  v2 reuses one
    # comm_index across every ncclComm with the same parallelism role, so
    # the rank set is the union of N sub-groups (e.g. {0..15} for TP when
    # there are 4 TP sub-groups of 4 ranks each).  In that case the pair
    # set is the join key: every pair is contained in *some* sub-group of
    # exactly one role, even though the union of ranks is identical across
    # roles.
    def _bucket(
        pos: str,
    ) -> Tuple[Dict[int, set], Dict[int, set]]:
        ranks_out: Dict[int, set] = {}
        pairs_out: Dict[int, set] = {}
        for cur, peer, tag_str in triples:
            try:
                ci = _extract_comm_index(tag_str, pos)
            except ValueError:
                continue
            ranks_out.setdefault(ci, set()).update([cur, peer])
            pairs_out.setdefault(ci, set()).add(
                (cur, peer) if cur < peer else (peer, cur)
            )
        return ranks_out, pairs_out

    if position == "auto":
        suffix_r, suffix_p = _bucket("suffix")
        prefix_r, prefix_p = _bucket("prefix")
        # Real configs have a handful of NCCL comms (TP/DP/PP/EP/CP/EMB ~= 4-8).
        # Whichever interpretation produces fewer distinct buckets is far more
        # likely to be the real comm_index field; the other will smear across
        # ~100 buckets because seq / channel digits are effectively random.
        if len(prefix_r) <= len(suffix_r):
            chosen, ci_to_ranks, ci_to_pairs = "prefix", prefix_r, prefix_p
        else:
            chosen, ci_to_ranks, ci_to_pairs = "suffix", suffix_r, suffix_p
    else:
        chosen = position
        ci_to_ranks, ci_to_pairs = _bucket(position)

    comm_info: Dict[str, dict] = {}
    for ci in sorted(ci_to_ranks.keys()):
        ranks = sorted(ci_to_ranks[ci])
        commId = f"synthetic_{ci:04d}"
        comm_info[commId] = {
            "comm_index": ci,
            "nranks": len(ranks),
            "gpuId_To_rank": {},
            # rank_To_rankInfo schema mirrors nsys_events.py:212-220 so
            # _build_rank_layout works.  We don't have host_name / gpuId here,
            # so populate with placeholders that are still distinct per rank.
            "rank_To_rankInfo": {
                str(r): {"gpuId": 0, "goal_rank": r, "host_name": f"goal_rank_{r}"}
                for r in ranks
            },
            # Extra field consumed by `resolve_comm_roles` when present:
            # set of unordered rank pairs that actually communicated under
            # this comm_index.  Used as a tiebreaker when the rank set
            # alone (a union across sub-groups) doesn't equal any single
            # .out group rank list.
            "_observed_pairs": [list(p) for p in sorted(ci_to_pairs.get(ci, set()))],
        }
    print(
        f"[parallelism_resolver] comm_index field detected at '{chosen}' position; "
        f"{len(comm_info)} distinct comms"
    )
    return comm_info, chosen


def write_parallelism_metadata_from_goal(
    output_path: str,
    goal_file_path: str,
    nemo_log_path: str,
    position: str = "auto",
) -> dict:
    """Top-level entry point for the goal-file-only path.

    Use this when you don't have nsys reports / comm_info on hand - just a
    finished .goal text file (the .bin is binary and harder to scan, so we
    require the .goal here) plus the original SLURM .out file.

    `position` selects the comm_index field location in the tag.  See
    `comm_info_from_goal` for details; "auto" works for both v1 and v2
    generators.

    The metadata also records the chosen `comm_index_position` so the htsim
    consumer (sim/atlahs/parallelism_metadata.cpp) can mirror the same
    extraction at flow time.
    """
    comm_info, chosen_position = comm_info_from_goal(goal_file_path, position=position)
    parallelism_groups = parse_nemo_log(nemo_log_path)
    comm_to_role = resolve_comm_roles(comm_info, parallelism_groups)
    metadata = build_parallelism_metadata(comm_info, parallelism_groups, comm_to_role)
    # Persist the detected layout so the C++ consumer applies the matching
    # extraction.  When this key is absent, the consumer falls back to the
    # legacy "suffix" interpretation (tag % 100).
    metadata["comm_index_position"] = chosen_position

    # Recover real hostnames from NCCL INFO prefixes in the same .out file
    # we just used for parallelism groups.  The goal-file-only path otherwise
    # leaves placeholder host names like "goal_rank_<N>" which are useless
    # for intra-host flow filtering.
    rank_to_host, hosts = parse_hosts_from_log(nemo_log_path)
    if hosts:
        metadata = attach_hosts_to_metadata(metadata, rank_to_host, hosts)

    with open(output_path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    return metadata


def _cli() -> None:
    """CLI entry: build a parallelism_metadata.json from .goal + .out only.

    Useful when you have a pre-existing GOAL trace but no nsys reports
    locally.  Run as a module:

        python -m generator_modules.parallelism_resolver \
            --goal trace/grok.goal --nemo-log trace/log-...out \
            --out trace/parallelism_metadata.json
    """
    import argparse

    parser = argparse.ArgumentParser(description=_cli.__doc__)
    parser.add_argument("--goal", required=True, help="Path to the .goal text file")
    parser.add_argument(
        "--nemo-log",
        required=True,
        help="Path to the Megatron / NeMo SLURM .out file from the same training run",
    )
    parser.add_argument(
        "--out", required=True, help="Where to write parallelism_metadata.json"
    )
    parser.add_argument(
        "--comm-index-position",
        choices=("auto", "suffix", "prefix"),
        default="auto",
        help=(
            "Where comm_index lives in the GOAL tag.  v1 nccl_goal_generator "
            "puts it in the last 2 digits ('suffix'); v2 nccl_generator_v2 "
            "puts it in the first 2 digits ('prefix').  Default 'auto' picks "
            "whichever interpretation yields fewer distinct comm_index values "
            "(real configs have <= 16 NCCL comms)."
        ),
    )
    args = parser.parse_args()
    metadata = write_parallelism_metadata_from_goal(
        output_path=args.out,
        goal_file_path=args.goal,
        nemo_log_path=args.nemo_log,
        position=args.comm_index_position,
    )
    n_unknown = sum(1 for v in metadata["comm_to_role"].values() if v == "UNKNOWN")
    roles_seen = sorted(set(metadata["comm_to_role"].values()) - {"UNKNOWN"})
    print(
        f"[parallelism_resolver] wrote {args.out}: {len(metadata['comm_to_role'])} comms, "
        f"roles found = {roles_seen}, unknown = {n_unknown}"
    )


if __name__ == "__main__":
    _cli()
