"""Best-effort, per-task snapshots. Only the daemon thread uses the AWS SDK."""

import base64
import json
import os
import threading
import time
import zlib
from collections import Counter, defaultdict
from queue import Empty, Full, Queue
from uuid import uuid4

from aggregate import BOUNDS, Histogram
from slot_history import (
    PHASE_ENDS,
    STATUS_CLASSES,
    guard_summary,
    latency_stats,
    phase_bins,
    phase_index,
)
from telemetry import identity

GROUPS = ("G1", "G2", "G3", "G4")
STALE_AFTER_S = 91  # First integer snapshot age greater than 90 seconds.


def add_stages(dest, source):
    for name, (total, bins) in source.items():
        row = dest.setdefault(name, [0, Counter()])
        row[0] += total
        row[1].update({int(index): n for index, n in bins.items()})


def stage_stats(classes):
    result = {}
    for kind, stages in classes.items():
        result[kind] = {}
        for name, (total, bins) in stages.items():
            q = latency_stats(bins)
            result[kind][name] = dict(
                n=q["n"], total_us=round(total), p50_ms=q["p50_ms"], p95_ms=q["p95_ms"]
            )
    return result


def reporter_groups():
    groups = os.environ.get("FLEET_REPORTER_GROUPS", "G2,G4").split(",")
    if len(set(groups)) != len(groups) or any(group not in GROUPS for group in groups):
        return ()
    return tuple(sorted(groups))


def pack_slots(slots):
    """Signed delta LEB128 vectors in column order, then one zlib stream."""
    columns = {"unix": slots["unix"], **slots["columns"]}
    raw = bytearray()
    other = {}
    keys = []
    for key, values in columns.items():
        if not all(isinstance(n, int) for n in values):
            other[key] = values
            continue
        keys.append(key)
        previous = 0
        for value in values:
            delta = value - previous
            previous = value
            n = 2 * delta if delta >= 0 else -2 * delta - 1
            while n >= 128:
                raw.append(128 | (n & 127))
                n >>= 7
            raw.append(n)
    return dict(
        n=len(slots["unix"]),
        keys=keys,
        other=other,
        expired=slots.get("expired", 0),
        delta_z64=base64.b64encode(zlib.compress(raw)).decode("ascii"),
    )


def resource_slots(slots, reasons=True, incident=True, supplemental=False):
    columns = {
        k: v
        for k, v in slots["columns"].items()
        if k in ("nvml.busy_ms", "nvml.covered_ms")
        or k.startswith("gpu_us.b")
        or (k.startswith("b") and k[1:].isdigit())
        or (reasons and k.startswith("r."))
        or (incident and k in ("arrivals", "s200", "s503", "sother", "s4xx"))
        or (supplemental and k in ("shadow.gpu_us", "cycle_us", "cycle_images"))
    }
    predictors = []
    residuals = columns.copy()
    batches = [(k, int(k[1:])) for k in columns if k.startswith("b") and k[1:].isdigit()]
    reasons = [(k, 1) for k in columns if k.startswith("r.")]
    statuses = [(k, 1) for k in STATUS_CLASSES if k in columns]
    for target, sources in (("s200", batches), ("s503", reasons), ("arrivals", statuses)):
        if target in columns and sources:
            residuals[target] = [
                count - sum(columns[key][i] * factor for key, factor in sources)
                for i, count in enumerate(columns[target])
            ]
            predictors.append([target, sources])
    packed = pack_slots({**slots, "columns": residuals})
    if predictors:
        packed["predictors"] = predictors
    return packed


def slot_bins(utc, histograms, stride=8):
    """Count successes by UTC slot and native histogram upper-bound index."""
    columns = {}
    for i, t in enumerate(utc):
        bins = histograms.get(t, histograms.get(str(t), {}))
        for index, n in bins.items():
            upper = min(len(BOUNDS), ((int(index) + stride - 1) // stride) * stride)
            key = str(upper)
            if key not in columns:
                columns[key] = [0] * len(utc)
            columns[key][i] += n
    return {**pack_slots({"unix": utc, "columns": columns}), "stride": stride}


def incident_evidence(data, histograms, peers, targets, *, include_rejections=True):
    """Keep neighboring UTC cells for peer loss and fresh-target count changes."""
    grid, columns = data["unix"], data["columns"]
    important = set()

    def around(t):
        slot = int(t // 30) * 30
        important.update((slot - 30, slot, slot + 30))

    for peer in peers.values():
        for key in ("boot_unix", "sigterm_exact_unix"):
            if peer.get(key) is not None:
                around(peer[key])
        for endpoint in peer.get("previous_gap", ()):
            around(endpoint)
        if "est_lo" in peer:
            for t in grid:
                if peer["est_lo"] - 60 <= t <= peer["est_hi"] + 30:
                    around(t)
    for (_, before), (t, after) in zip(targets, targets[1:]):
        if before != after:
            around(t)
    rejected = columns.get("s503", [0] * len(grid))
    bad = {i for i, n in enumerate(rejected) if n}
    indices = [i for i, t in enumerate(grid) if t in important or (include_rejections and i in bad)]
    utc = [grid[i] for i in indices]
    counts = {
        k: [v[i] for i in indices]
        for k, v in columns.items()
        if k in ("arrivals", "s200", "s503") or k.startswith("r.")
    }
    return dict(
        slots=pack_slots({"unix": utc, "columns": counts}),
        http200_slot_bins_packed=slot_bins(utc, histograms, 16) if histograms is not None else None,
        rejected_slots=len(bad),
        covered_rejected_slots=len(bad.intersection(indices)),
    )


_QINDEX = {round(q, 2): i for i, q in enumerate(BOUNDS)}
_QINDEX[">65536"] = len(BOUNDS)


def stage_table(group):
    """Columns are (n, total_us, p50 index, p95 index), by class then name."""
    names = sorted(group["stages"])
    classes = group.get("stage_classes", {})
    rows = []
    for values in (group["stages"], classes.get("saturated", {}), classes.get("non_saturated", {})):
        for name in names:
            v = values.get(name)
            if v:
                rows.append([v["n"], v["total_us"], _QINDEX[v["p50_ms"]], _QINDEX[v["p95_ms"]]])
            else:
                rows.append([0, 0, 0, 0])
    return {"names": names, "rows": rows}


def compact(fields, essential=False):
    fields = fields.copy()

    def pack(data):
        if essential:
            columns = {
                k: v
                for k, v in data["columns"].items()
                if k in ("arrivals", "s200", "s4xx", "s503", "sother", "cycle_us", "cycle_images")
                or k.startswith(("r.", "shadow.", "guard.", "gpu_us.b", "nvml."))
                or (k.startswith("b") and k[1:].isdigit())
            }
            data = {**data, "columns": columns}
        return pack_slots(data)

    if "slot30" in fields:
        fields["slot30_packed"] = pack(fields.pop("slot30"))
    if "fleet" in fields:
        fleet = fields["fleet"].copy()
        groups = {}
        for group, data in fleet["groups"].items():
            # The full per-phase cross table is derivable from these exact slots.
            groups[group] = dict(
                slots=pack(data),
                http200_slot_bins_packed=data.get("http200_slot_bins_packed"),
                latency200=data.get("latency200"),
                prefetch=data.get("prefetch", {}),
                **({"guard": data["guard"]} if "guard" in data else {}),
                **(
                    {"overload_by_task": data["overload_by_task"]}
                    if "overload_by_task" in data
                    else {}
                ),
                phase_status=data.get("phase_status"),
                stages=data.get("stages", {}),
                stage_classes=data.get("stage_classes", {}),
                box_cases=data.get("box_cases", []),
                box_diff_share=data.get("box_diff_share"),
                box_compared=data.get("box_compared", 0),
                shadow_accuracy=data.get("shadow_accuracy", {}),
                totals=data["totals"],
                phase_counts={
                    p: {
                        k: v
                        for k, v in counts.items()
                        if k
                        in ("arrivals", "s200", "s503", "shadow.compared", "shadow.above_either")
                    }
                    for p, counts in data["phases"].items()
                },
            )
        fleet["groups"] = groups
        fields["fleet"] = fleet
    return fields


def precision_evidence(data):
    """Compact payload for one task or one merged group. Times use monotonic milliseconds."""
    policies = data.get("overload_by_task", {})
    if "overload" in data:
        policy = data["overload"]
        policies = {data.get("task", "self"): policy}
    if not policies and "guard" not in data:
        return {}
    tasks = {}
    for task, policy in policies.items():
        # Switches alternate between the two modes. Store one absolute time,
        # then elapsed milliseconds for each transition retained by the worker.
        events = policy.get("transitions")
        if events is None:
            events = [(e["monotonic_s"], e["mode"]) for e in policy["precision_switch"]]
        times = [round(t * 1000) for t, _ in events]
        tasks[task] = dict(
            mode=policy["mode"],
            transition_count=policy["transition_count"],
            changed_ms=round(policy["changed_monotonic_s"] * 1000),
            first_mode=events[0][1] if events else None,
            switch_ms=times[:1] + [b - a for a, b in zip(times, times[1:])],
            dwell_ms={k: round(v * 1000) for k, v in policy["dwell_s"].items()},
        )
    result = {"tasks": tasks}
    if "guard" in data:
        guard = data["guard"]
        result["guard"] = {k: guard[k] for k in ("eligible", "rerun", "f")}
        if guard["slots"]:
            result["guard"]["slots"] = pack_slots(
                dict(
                    unix=[row[0] for row in guard["slots"]],
                    columns={
                        name: [row[i] for row in guard["slots"]]
                        for i, name in ((1, "eligible"), (2, "rerun"))
                    },
                )
            )
    return result


def merge(items, now, origin=None, previous=None):
    latest = {}
    for row in items:
        key = row["task_id"]
        if key not in latest or row["version"] > latest[key]["version"]:
            latest[key] = row
    groups = defaultdict(lambda: defaultdict(Counter))
    totals = defaultdict(Counter)
    machines = {}
    cases = defaultdict(list)
    counts = Counter()
    stale = []
    expired = []
    ages = {}
    last_seen = {}
    stale_at = {}
    ok_totals = defaultdict(Counter)
    ok_slots = defaultdict(lambda: defaultdict(Counter))
    missing_latency = set()
    prefetch = defaultdict(Counter)
    switches = defaultdict(dict)
    guards = defaultdict(Counter)
    histograms = defaultdict(dict)
    stage_us = defaultdict(Counter)
    classified = defaultdict(lambda: defaultdict(dict))
    arrivals = []
    previous = previous or {}
    prior_peer = previous.get("peer_observations", {})
    peers = {}
    for task, row in latest.items():
        data = row["data"]
        group = data["group_id"]
        for kind, stats in data.get("class_bins", {}).items():
            add_stages(classified[group][kind], stats)
        cases[group].extend(
            dict(case, task=task) for case in data.get("shadow", {}).get("box_cases", ())
        )
        cpu = {}
        for name, bins in data.get("cpu_pct_hist", {}).items():
            total = sum(bins.values())
            quantiles = []
            count = 0
            for lower, num in sorted((int(k), v) for k, v in bins.items()):
                count += num
                while len(quantiles) < 2 and count * 100 >= total * (50, 95)[len(quantiles)]:
                    quantiles.append(lower)
            cpu[name] = quantiles
        if cpu or data.get("machine"):
            machines[task] = dict(group=group, machine=data.get("machine"), cpu_pct_p50_p95=cpu)
        counts[group] += 1
        prefetch[group].update(data.get("prefetch", {}))
        if "guard" in data:
            for name in ("eligible", "rerun"):
                guards[group][name] += data["guard"][name]
        if "overload" in data:
            policy = data["overload"]
            switches[group][task] = {
                k: policy[k]
                for k in (
                    "mode",
                    "changed_monotonic_s",
                    "dwell_s",
                    "transition_count",
                    "transitions_omitted",
                )
            }
            switches[group][task]["transitions"] = [
                [e["monotonic_s"], e["mode"]] for e in policy["precision_switch"]
            ]

        rows = groups[group]  # Keep registered tasks that have received no requests.
        if "http200_bins" in data:
            ok_totals[group].update({int(i): n for i, n in data["http200_bins"].items()})
            for utc, bins in data["http200_slot_bins"].items():
                ok_slots[group][int(utc)].update({int(i): n for i, n in bins.items()})
        else:
            missing_latency.add(group)
        for key, bins in data.get("stage_bins", {}).items():
            hist = histograms[group].setdefault(key, Histogram())
            hist.bins = [a + b for a, b in zip(hist.bins, bins, strict=True)]
            stage_us[group][key] += data.get("stages", {}).get(key, {}).get("total_us", 0)
        ages[task] = max(0, int(now - data["end_unix"]))
        last_seen[task] = data["end_unix"]
        stale_at[task] = None if data["final"] else last_seen[task] + STALE_AFTER_S
        if ages[task] >= STALE_AFTER_S and not data["final"]:
            stale.append(task)
        old = prior_peer.get(task, {})
        peer = {"boot_unix": data.get("start_unix"), "group_id": group}
        if data.get("sigterm_unix") is not None:
            peer["sigterm_exact_unix"] = data["sigterm_unix"]
        if task in stale:
            # est_lo is the last snapshot and est_hi is the first query that
            # observed staleness. Neither timestamps the actual host failure.
            peer["est_lo"] = last_seen[task]
            peer["est_hi"] = old.get("est_hi", now) if old.get("est_lo") == last_seen[task] else now
        elif "est_hi" in old:
            peer["previous_gap"] = [old["est_lo"], old["est_hi"]]
        elif "previous_gap" in old:
            peer["previous_gap"] = old["previous_gap"]
        peers[task] = peer
        slots = data["slot30"]
        if slots["expired"]:
            expired.append(task)
        for index, utc in enumerate(slots["unix"]):
            slot = rows[utc]
            for col, values in slots["columns"].items():
                if col.startswith("p") and col.endswith("_ms"):
                    continue  # Per-task quantiles cannot be added.
                value = values[index]
                if col == "queue_max":
                    slot[col] = max(slot[col], value)
                else:
                    slot[col] += value
                    totals[group][col] += value
                if col == "arrivals" and value:
                    arrivals.append(utc)
    result = {}
    estimated = origin is None
    origin = origin if origin is not None else min(arrivals, default=None)
    for group, rows in groups.items():
        utc = sorted(rows)
        phases = defaultdict(Counter)
        for t in utc:
            i = phase_index(t, origin)
            if i is not None:
                phases[i].update({k: v for k, v in rows[t].items() if k != "queue_max"})
        diff = sum(v for k, v in totals[group].items() if k.startswith("shadow.box_diff_"))
        n_box = diff + sum(v for k, v in totals[group].items() if k.startswith("shadow.box_same_"))
        compared = totals[group].get("shadow.compared", 0)
        accuracy = {
            key + "_share": totals[group].get("shadow." + key, 0) / compared if compared else None
            for key in ("above_2d", "above_3d", "above_either")
        }
        columns = {
            k: [rows[t][k] for t in utc] for k in sorted({k for row in rows.values() for k in row})
        }
        result[group] = dict(
            **(
                {
                    "guard": guard_summary(
                        guards[group]["eligible"], guards[group]["rerun"], utc, columns
                    )
                }
                if group in guards
                else {}
            ),
            http200_slot_bins_packed=slot_bins(utc, ok_slots[group])
            if group not in missing_latency
            else None,
            # Kept in memory only; the wire encoder chooses one histogram grid.
            _ok_slots=dict(ok_slots[group]) if group not in missing_latency else None,
            stage_classes=stage_stats(classified[group]),
            prefetch=dict(prefetch[group]),
            **({"overload_by_task": switches[group]} if switches[group] else {}),
            latency200=dict(
                **latency_stats(ok_totals[group]),
                phases=[latency_stats(b) for b in phase_bins(ok_slots[group], origin)],
                missing=group in missing_latency,
            ),
            phase_status=[[phases[i][k] for k in STATUS_CLASSES] for i in range(len(PHASE_ENDS))],
            box_cases=sorted(cases[group], key=lambda c: c["unix"])[-20:],
            unix=utc,
            stages={
                k: dict(n=sum(h.bins), total_us=stage_us[group][k], p50_ms=q[0], p95_ms=q[1])
                for k, h in histograms[group].items()
                if (q := h.percentiles())[0] is not None
            },
            columns=columns,
            box_diff_share=diff / n_box if n_box else None,
            box_compared=n_box,
            shadow_accuracy={"compared": compared, **accuracy},
            totals=dict(totals[group]),
            phases=dict(phases),
        )
    missing = {g: 2 - counts[g] for g in GROUPS if counts[g] < 2}
    for task, peer in prior_peer.items():
        if task in peers:
            continue
        last = previous["last_seen_unix"][task]
        peers[task] = {**peer, "missing_from_query": True}
        if "sigterm_exact_unix" not in peer:
            peers[task].update(est_lo=last, est_hi=peer.get("est_hi", now))
            stale.append(task)
        last_seen[task] = last
        stale_at[task] = previous["stale_at_unix"][task]
    # One successful DDB observation per UTC slot: fresh, non-final task rows;
    # this is neither ALB registration count nor an imputed value between reads.
    observed = [list(entry) for entry in previous.get("target_observations", ())]
    slot = int(now // 30) * 30
    active = sum(not row["data"]["final"] and key not in stale for key, row in latest.items())
    if observed and observed[-1][0] == slot:
        observed[-1][1] = active
    else:
        observed.append([slot, active])
    return dict(
        peer_observations=peers,
        target_observations=observed[-96:],
        groups=result,
        machines=machines,
        tasks=len(latest),
        missing=missing,
        stale=sorted(stale),
        expired=sorted(expired),
        age_s=ages,
        last_seen_unix=last_seen,
        stale_at_unix=stale_at,
        partial=bool(stale or expired or missing),
        origin_unix=origin,
        origin_estimated=estimated,
        as_of_unix=int(now),
    )


def sdk_client():
    import botocore.session
    from botocore.config import Config

    return botocore.session.get_session().create_client(
        "dynamodb",
        config=Config(connect_timeout=0.3, read_timeout=0.5, retries={"total_max_attempts": 1}),
    )


class Fleet:
    def __init__(self, table, task, group, client_factory=sdk_client):
        self.table = table
        self.task = task or f"{group}-{uuid4().hex}"
        self.ecs_task = task
        self.metadata_attempts = 0
        self.next_metadata = 0
        self.group = group
        self.reporters = reporter_groups()
        self.factory = client_factory
        self.client = None
        self.seq = 0
        self.generation = time.time_ns()
        self.queue = Queue(maxsize=1)
        self.thread = None
        self.result = None
        self.status = "off" if not table else "waiting"
        origin = os.environ.get("MEASUREMENT_START_UNIX", "")
        self.origin = int(origin) if origin else None

    def submit(self, data):
        if not self.table or not self.task:
            return None
        if self.thread is None:
            self.thread = threading.Thread(target=self.work, name="aggregate-store", daemon=True)
            self.thread.start()
        self.seq += 1
        ack = threading.Event()
        # Single producer on the event loop. Replace an obsolete queued snapshot.
        try:
            self.queue.put_nowait((self.seq, data, ack))
        except Full:
            try:
                discarded = self.queue.get_nowait()
                discarded[2].set()
            except Empty:
                pass
            self.queue.put_nowait((self.seq, data, ack))
        return ack

    def work(self):
        while True:
            seq, data, ack = self.queue.get()
            try:
                self.exchange(seq, data)
                self.status = "ok"
            except Exception as exc:
                self.status = type(exc).__name__[:48]
            finally:
                ack.set()
            if data["final"]:
                return

    def refresh_metadata(self):
        now = time.monotonic()
        if (
            self.ecs_task
            or self.metadata_attempts >= 3
            or now < self.next_metadata
            or not os.environ.get("ECS_CONTAINER_METADATA_URI_V4")
        ):
            return
        self.next_metadata = now + 30 * 2**self.metadata_attempts
        self.metadata_attempts += 1
        # Metadata availability must never suppress the snapshot write.
        try:
            self.ecs_task = identity().get("task")
        except Exception:
            self.ecs_task = None

    def exchange(self, seq, data):
        self.refresh_metadata()
        if self.ecs_task and self.ecs_task != self.task:
            data = {**data, "ecs_task_alias": self.ecs_task}
        if self.client is None:
            self.client = self.factory()
        version = self.generation * 10**9 + seq
        blob = zlib.compress(json.dumps(data, separators=(",", ":")).encode())
        if len(blob) > 380_000:
            raise ValueError("task snapshot exceeds item allowance")
        self.client.put_item(
            TableName=self.table,
            Item=dict(
                run_key={"S": "fleet"},
                task_id={"S": self.task},
                group_id={"S": self.group},
                version={"N": str(version)},
                payload={"B": blob},
            ),
            ConditionExpression="attribute_not_exists(#v) OR #v < :v",
            ExpressionAttributeNames={"#v": "version"},
            ExpressionAttributeValues={":v": {"N": str(version)}},
        )
        if self.group not in self.reporters or data["final"]:
            return
        kwargs = dict(
            TableName=self.table,
            ConsistentRead=True,
            KeyConditionExpression="run_key = :key",
            ExpressionAttributeValues={":key": {"S": "fleet"}},
        )
        rows = []
        for _ in range(32):
            page = self.client.query(**kwargs)
            for item in page["Items"]:
                if len(rows) >= 128:
                    raise ValueError("excess task rows")
                decoder = zlib.decompressobj()
                raw = decoder.decompress(item["payload"]["B"], 1024 * 1024)
                if not decoder.eof:
                    raise ValueError("invalid task snapshot")
                rows.append(
                    dict(
                        task_id=item["task_id"]["S"],
                        version=int(item["version"]["N"]),
                        data=json.loads(raw),
                    )
                )
            if not page.get("LastEvaluatedKey"):
                self.result = merge(rows, time.time(), self.origin, self.result)
                return
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]
        raise ValueError("excess query pages")
