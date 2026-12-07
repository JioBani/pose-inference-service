import asyncio
import base64
import json
import os
import sys
import threading
import time
import zlib
from bisect import bisect_left
from collections import Counter, deque
from concurrent.futures import Future
from heapq import heapify, heappop, heappush
from queue import Queue

from aggregate import BOUNDS, Aggregate, Histogram
from config import group_id
from fleet import (
    GROUPS,
    Fleet,
    add_stages,
    compact,
    incident_evidence,
    pack_slots,
    precision_evidence,
    resource_slots,
    slot_bins,
    stage_stats,
    stage_table,
)
from native_log import NativeLog
from slot_history import (
    PHASE_ENDS,
    STATUS_CLASSES,
    SlotHistory,
    guard_summary,
    latency_stats,
    phase_bins,
    phase_index,
)
from telemetry import Resources, identity

AGGREGATE_BYTES = 2304
LIFECYCLE_BYTES = 1024
FLEET_PERIODIC_BYTES = 64800  # Four potential reporters, two copies per 360 s.
ROUTINE_BYTES = 300  # Per task in the same window.
DROP_NOTICE_BYTES = 48


def coarsen(bins, stride):
    result = Counter()
    for idx, count in bins.items():
        upper = min(len(BOUNDS), ((int(idx) + stride - 1) // stride) * stride)
        result[upper] += count
    return result


def encode(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False)


class BackgroundIO:
    """One daemon and one outstanding call. A stuck native call cannot build a queue."""

    def __init__(self):
        self.jobs = Queue(1)
        self.worker = None
        self.pending = None

    def work(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            callback, result = job
            try:
                result.set_result(callback())
            except Exception as exc:
                result.set_exception(exc)

    async def call(self, callback, timeout):
        if self.pending is not None and not self.pending.done():
            return None
        if self.worker is None:
            self.worker = threading.Thread(target=self.work, daemon=True)
            self.worker.start()
        self.pending = Future()
        self.jobs.put_nowait((callback, self.pending))
        result = asyncio.wrap_future(self.pending)
        result.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        try:
            return await asyncio.wait_for(asyncio.shield(result), timeout)
        except Exception:
            return None

    def close(self):
        if self.worker is not None and self.jobs.empty():
            self.jobs.put_nowait(None)


class OutputWriter:
    """Keep a reserved queue for lifecycle records. Only this daemon writes."""

    def __init__(self, stream):
        self.stream = stream
        self.condition = threading.Condition()
        self.jobs = []
        self.sequence = 0
        self.busy = False
        self.closing = False
        self.thread = None
        self.completed = deque(maxlen=2)
        self.dropped = self.reported = 0

    def submit(self, event, line, emit_if):
        priority = (
            0
            if event in ("fail_stop", "bind_error", "config_error")
            else 1
            if event in ("starting", "ready", "sigterm", "draining", "stopped", "final")
            else 2
        )
        with self.condition:
            if len(self.jobs) >= 16 and priority < 2:
                routine = next((i for i, job in enumerate(self.jobs) if job[0] == 2), None)
                if routine is not None:
                    discarded = self.jobs.pop(routine)
                    heapify(self.jobs)
                    self.dropped += 1
                    discarded[-1].set_result(False)
            if self.closing or (priority == 2 and (self.busy or self.jobs)) or len(self.jobs) >= 16:
                self.dropped += 1
                return None
            future = Future()
            future.set_running_or_notify_cancel()
            self.sequence += 1
            heappush(self.jobs, (priority, self.sequence, line, emit_if, future))
            if self.thread is None:
                self.thread = threading.Thread(target=self.work, name="stdout-writer", daemon=True)
                self.thread.start()
            self.condition.notify()
            return future

    def work(self):
        while True:
            with self.condition:
                while not self.jobs and not self.closing:
                    self.condition.wait()
                if not self.jobs:
                    return
                if len(self.completed) == 2:
                    delay = self.completed[0] + 1 - time.monotonic()
                    if delay > 0:
                        self.condition.wait(delay)
                        continue
                priority, _, line, emit_if, future = heappop(self.jobs)
                self.busy = True
                dropped = self.dropped
            success = False
            try:
                if emit_if is None or emit_if():
                    if dropped > self.reported:
                        line = (
                            line[:-1]
                            + ',"dropped_log_lines_since_last":'
                            + str(dropped - self.reported)
                            + "}"
                        )
                    written = False
                    for attempt in range(2 if priority < 2 else 1):
                        try:
                            if not written:
                                self.stream.write(line + "\n")
                                written = True
                            self.stream.flush()
                            success = True
                            break
                        except (InterruptedError, BlockingIOError):
                            if attempt == 0:
                                time.sleep(0.01)
            except Exception:
                pass
            with self.condition:
                if success:
                    self.completed.append(time.monotonic())
                    self.reported = dropped
                else:
                    self.dropped += 1
                self.busy = False
            future.set_result(success)

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.notify()


class Metrics:
    def __init__(self, profile="normal", backend="fake", stream=None, interval=30):
        self.native = NativeLog()
        self.backend = backend
        self.profile = profile
        try:
            metadata = identity()
        except (TypeError, AttributeError):
            metadata = {"target": "unknown"}
        self.identity = {**metadata, "group_id": group_id()}
        self.fleet = Fleet(
            os.getenv("AGGREGATE_TABLE", ""), self.identity.get("task"), self.identity["group_id"]
        )
        self.identity["task"] = self.fleet.task
        self.fleet_period = None
        self.fleet_publishing = False
        self.log_bytes = {"fleet": deque(), "local": deque(), "routine": deque()}
        self.stream = stream if stream is not None else sys.stdout
        self.resources = Resources(backend == "real", self.identity.get("instance_type"))
        self.prefetch_counts = None
        self.overload = None
        self.guard_eligible = self.guard_rerun = 0
        self.output = OutputWriter(self.stream)
        self.sampler = BackgroundIO()
        self.cuda_reader = BackgroundIO()
        self.interval = interval
        self.aggregate = Aggregate(time.monotonic(), round(time.time(), 3))
        self.slots = SlotHistory(self.aggregate.start, self.aggregate.unix)
        self.sigterm_unix = None
        self.gpu_events = deque()
        self.gpu_by_batch = Counter()
        self.model_runs = Counter()
        self.timeouts = Counter()
        self.error_counts = Counter()
        self.http_errors = Counter()
        self.shadow = dict(
            compared=0, above_2d_share=None, above_3d_share=None, above_either_share=None
        )
        self.statuses = Counter()
        self.rejected = Counter()
        self.cancelled = self.errors = 0
        self.last_error = None
        self.resource = {}
        self.gpu_busy_ms = 0.0
        self.gpu_covered_ms = 0.0
        self.stage_ms = Counter()
        self.queue_limit = int(os.getenv("QUEUE_LIMIT", "4"))
        self.class_slot = None
        self.class_busy = False
        self.class_current = {}
        self.class_closed = {"saturated": {}, "non_saturated": {}}
        self.stage_hist = {
            key: Histogram()
            for key in (
                "upload",
                "decode",
                "preprocess",
                "detector",
                "pose",
                "postprocess",
                "serialization",
                "worker_wait",
                "decode_thread_wait",
                "loop_lag",
                "cycle_per_image",
            )
        }

    def stage_observe(self, key, ms):
        self.advance_class(time.monotonic())
        self.stage_ms[key] += ms
        idx = bisect_left(BOUNDS, ms)
        self.stage_hist[key].bins[idx] += 1
        if key not in self.class_current:
            self.class_current[key] = [0, Counter()]
        row = self.class_current[key]
        row[0] += ms * 1000
        row[1][idx] += 1

    def advance_class(self, now):
        utc = self.slots.key(now)
        if utc != self.class_slot:
            kind = "saturated" if self.class_busy else "non_saturated"
            add_stages(self.class_closed[kind], self.class_current)
            self.class_current = {}
            self.class_slot = utc
            self.class_busy = self.slots.depth >= self.queue_limit

    def class_bins(self):
        result = {}
        for key, stages in self.class_closed.items():
            result[key] = {}
            add_stages(result[key], stages)
        add_stages(result["saturated" if self.class_busy else "non_saturated"], self.class_current)
        return result

    def format_event(self, event, fields):
        if event == "starting" and not self.fleet.reporters:
            fields["fleet_warning"] = "invalid FLEET_REPORTER_GROUPS; local snapshots only"
        native = fields.get("native")
        if native is not None:
            fields["native"] = {"counts": native["counts"]}
        row = {**self.identity, "event": event, **fields}
        line = encode(row)
        if event == "ready" and "cuda_graphs" in fields and len(line) + 1 > LIFECYCLE_BYTES:
            # Keep every mode/stage/batch result even with long task metadata.
            packed = zlib.compress(encode(fields["cuda_graphs"]).encode("ascii"))
            row["cuda_graphs"] = {"zlib64": base64.b64encode(packed).decode("ascii")}
            line = encode(row)
            if len(line) + 1 > LIFECYCLE_BYTES:
                line = encode({k: row[k] for k in ("event", "group_id", "health", "cuda_graphs")})
        if event == "aggregate":
            if len(line) + 1 <= AGGREGATE_BYTES:
                return line
            # Keep mandatory measurements. Resource detail and stage wall times
            # are supplemental. The schema bounds all maps and history length.
            for key in ("stage_wall_ms", "gpu", "cpu_pct", "rss_bytes"):
                fields.pop(key, None)
            packet = zlib.compress(encode(fields).encode("ascii"))
            line = encode(
                dict(
                    target=self.identity["target"][:64],
                    group_id=self.identity["group_id"],
                    event=event,
                    zlib64=base64.b64encode(packet).decode("ascii"),
                )
            )
            return line
        if event in ("draining", "stopped") and len(line) + 1 > 400:
            return encode(
                dict(
                    event=event,
                    group_id=self.identity["group_id"],
                    task=str(self.identity.get("task", ""))[-40:],
                    health=fields.get("health"),
                    drain_reason=fields.get("drain_reason"),
                )
            )
        if len(line) + 1 > LIFECYCLE_BYTES:
            row = dict(
                target=self.identity["target"][:64],
                group_id=self.identity["group_id"],
                event=event,
                details_omitted=True,
            )
            for key in ("health", "cause", "fleet_warning"):
                if key in fields:
                    value = fields[key]
                    row[key] = value[:64] if isinstance(value, str) else value
            if "trace" in fields:
                row["trace"] = [
                    dict(
                        type=f["type"][:48],
                        frames=[s.rsplit("/", 1)[-1][:48] for s in f["frames"][-2:]],
                    )
                    for f in fields["trace"][:3]
                ]
            line = encode(row)
            if len(line) + 1 > LIFECYCLE_BYTES:
                line = encode(
                    dict(event=event, group_id=self.identity["group_id"], details_omitted=True)
                )
        return line

    def lines(self, event, fields):
        line = self.format_event(event, fields)
        if event != "aggregate" or (
            len(line) + 1 <= AGGREGATE_BYTES and not fields.get("evidence")
        ):
            return [line]
        packet = json.loads(line)
        if "zlib64" not in packet:
            packet = dict(
                event="aggregate",
                group_id=self.identity["group_id"],
                zlib64=base64.b64encode(zlib.compress(encode(fields).encode())).decode(),
            )
        data = packet.pop("zlib64")
        import hashlib

        packet["snapshot_id"] = hashlib.sha256(data.encode("ascii")).hexdigest()[:16]
        step = (
            AGGREGATE_BYTES
            - DROP_NOTICE_BYTES
            - len(encode(dict(packet, part=99999, parts=99999, zlib64="")))
            - 1
        )
        chunks = [data[i : i + step] for i in range(0, len(data), step)]
        return [
            encode(dict(packet, part=i, parts=len(chunks), zlib64=chunk))
            for i, chunk in enumerate(chunks, 1)
        ]

    async def event(self, event, *, emit_if=None, **fields):
        lines = self.lines(event, fields)
        if fields.get("final"):
            await self.final_lines(lines)
        else:
            for line in lines:
                await self.write_line(event, line, emit_if)

    async def final_lines(self, lines):
        # Queue all parts in order before the first write finishes. Their bounded
        # waits run concurrently, so a blocked pipe costs at most one wait.
        writes = await asyncio.gather(*(self.write_line("final", line, None) for line in lines))
        return all(written is not False for written in writes)

    @property
    def dropped_lines(self):
        return self.output.dropped

    async def write_line(self, event, line, emit_if):
        work = self.output.submit(event, line, emit_if)
        if work is None:
            return False
        # Timing out the waiter must not cancel the queued lifecycle record.
        future = asyncio.wrap_future(work)
        done, _ = await asyncio.wait({future}, timeout=2 if event != "aggregate" else 1.1)
        return bool(done) and future.result()

    def available(self, lane):
        now = time.monotonic()
        used = self.log_bytes[lane]
        while used and used[0][0] <= now - 360:
            used.popleft()
        # At most two tasks per group. Each task reserves 6,800 bytes for
        # drain/final; distribute the periodic allowance among potential writers.
        writer_groups = self.fleet.reporters or GROUPS
        limit = (
            6800 + FLEET_PERIODIC_BYTES // (2 * len(writer_groups))
            if lane == "fleet"
            else 6800
            if lane == "local"
            else ROUTINE_BYTES
        )
        return limit - sum(n for _, n in used)

    def reserve(self, lane, size):
        if size > self.available(lane):
            return False
        self.log_bytes[lane].append((time.monotonic(), size))
        return True

    def snapshot_lines(self, fields, cap):
        lines, size = self._snapshot_lines(fields, cap)
        # Spend the remaining allowance on optional measurements, independently.
        # A large box list must not suppress compact timing or machine evidence.
        if size + 80 >= cap:
            return lines, size
        envelopes = [json.loads(line) for line in lines]
        if "zlib64" not in envelopes[0]:
            return lines, size
        payload = json.loads(
            zlib.decompress(base64.b64decode("".join(row["zlib64"] for row in envelopes)))
        )
        if "fleet" in fields:
            fleet = fields["fleet"]
            target = payload.get("fleet", {})
            pairs = [(v, fleet["groups"][g]) for g, v in target.get("groups", {}).items()]
            extras = [(target, "machines", fleet.get("machines"))]
        else:
            pairs = [(payload, fields)]
            extras = [
                (payload, "machine", fields.get("machine")),
                (payload, "cpu_pct", fields.get("cpu_pct")),
            ]
        for target, source in pairs:
            slots = source.get("slot30", source)
            totals = {
                key: sum(values)
                for key, values in slots.get("columns", {}).items()
                if key in ("shadow.gpu_us", "cycle_us", "cycle_images")
            }
            extras.insert(0, (target, "timing_totals", totals))
            cases = source.get("box_cases", source.get("shadow", {}).get("box_cases", []))
            if cases:
                extras.append((target, "box_cases", cases[-2:]))
        for target, key, value in extras:
            if not value or target.get(key):
                continue
            target[key] = value
            trial = self.lines("aggregate", payload.copy())
            used = sum(len(s) + 65 + DROP_NOTICE_BYTES for s in trial)
            if used <= cap:
                lines, size = trial, used
            else:
                del target[key]
        return lines, size

    def _snapshot_lines(self, fields, cap):
        def wire(lines):
            return sum(len(s) + 1 + 64 + DROP_NOTICE_BYTES for s in lines)

        if "fleet" in fields:
            sources = fields["fleet"]["groups"]
        else:
            sources = {fields.get("group_id", self.identity["group_id"]): fields}
        precision = {
            g: evidence for g, src in sources.items() if (evidence := precision_evidence(src))
        }

        def render(event, candidate):
            if precision:
                candidate = {**candidate, "precision_v1": precision}
            return self.lines(event, candidate)

        original = fields
        if "fleet" in fields:
            fleet = fields["fleet"]
            fields = {
                **fields,
                "fleet": {
                    **fleet,
                    "groups": {
                        g: {k: v for k, v in data.items() if k != "_ok_slots"}
                        for g, data in fleet["groups"].items()
                    },
                },
            }
        fields = {k: v for k, v in fields.items() if k != "http200_slot_bins"}
        if "http200_slot_bins" in original:
            fields["http200_slot_bins_packed"] = slot_bins(
                fields["slot30"]["unix"], original["http200_slot_bins"]
            )
        fields["evidence"] = True
        lines = render("aggregate", fields.copy())
        if wire(lines) > cap:
            lines = render("aggregate", compact(fields))
        if wire(lines) > cap and "http200_phase_bins" in fields:
            # Keep mandatory evidence ahead of the optional slot detail and samples.
            keys = (
                "task",
                "group_id",
                "final",
                "store",
                "drain_copy",
                "start_unix",
                "end_unix",
                "elapsed_ms",
                "received",
                "http_status",
                "throughput_200_rps",
                "stages",
                "phase_status",
                "phase_origin_unix",
                "phase_origin_estimated",
                "latency200",
                "expired_slots",
            )
            core = {k: fields[k] for k in keys if k in fields}
            core["sigterm_unix"] = fields.get("sigterm_unix")
            core["http200_slot_bins_packed"] = fields.get("http200_slot_bins_packed")
            core.update(
                evidence=True,
                stage_classes=fields.get("stage_classes", {}),
                slot30_packed=resource_slots(fields["slot30"]),
            )
            if "prefetch" in fields:
                core["prefetch"] = fields["prefetch"]
            shadow = fields["shadow"]
            core["shadow"] = {
                k: shadow.get(k, 0)
                for k in ("compared", "above_2d", "above_3d", "above_either", "skipped_large")
            }
            n = core["shadow"]["compared"]
            core["shadow"]["matched"] = n - core["shadow"]["above_either"]
            core["shadow"]["match_share"] = 1 - core["shadow"]["above_either"] / n if n else None
            core["supplemental_omitted"] = True
            # Report exact native-bin percentiles even when mergeable counts
            # need coarser bounds to fit a terminal record.
            for stride in (1, 2, 4, 8, 16, 32, 128):
                core["http200_bin_stride"] = stride
                core["http200_bins"] = coarsen(fields["http200_bins"], stride)
                core["http200_phase_bins"] = [
                    coarsen(b, stride) for b in fields["http200_phase_bins"]
                ]
                lines = render("aggregate", core.copy())
                if wire(lines) <= cap:
                    rich = {**core, "slot30_packed": pack_slots(original["slot30"])}
                    detailed = render("aggregate", rich.copy())
                    if wire(detailed) <= cap:
                        lines = detailed
                        for n_cases in (20, 8, 2):
                            cases = shadow.get("box_cases", [])[-n_cases:]
                            if not cases:
                                break
                            trial = render(
                                "aggregate",
                                {**rich, "shadow": {**core["shadow"], "box_cases": cases}},
                            )
                            if wire(trial) <= cap:
                                lines = trial
                                break
                    return lines, wire(lines)
        if wire(lines) > cap:
            # Preserve counts and group histories ahead of redundant local diagnostics.
            keep = (
                "evidence",
                "stage_classes",
                "task",
                "group_id",
                "final",
                "end_unix",
                "start_unix",
                "sigterm_unix",
                "received",
                "throughput_200_rps",
                "http_status",
                "phase_status",
                "phase_origin_unix",
                "phase_origin_estimated",
                "latency200",
                "http200_bins",
                "http200_phase_bins",
                "http200_slot_bins_packed",
                "stages",
                "slot30",
                "fleet",
                "store",
                "drain_copy",
            )
            fields = {k: fields[k] for k in keep if k in fields}
            if "shadow" in original:
                fields["shadow"] = {k: v for k, v in original["shadow"].items() if k != "box_cases"}
            fields["supplemental_omitted"] = True
            lines = render("aggregate", compact(fields, essential=True))
        if wire(lines) > cap and "fleet" in fields:
            snapshot = fields["fleet"]
            for count in (8, 2, 0):
                groups = {
                    g: {**v, "box_cases": v.get("box_cases", [])[-count:] if count else []}
                    for g, v in snapshot["groups"].items()
                }
                fields = {
                    **fields,
                    "fleet": {**snapshot, "groups": groups, "box_case_limit": count},
                }
                lines = render("aggregate", compact(fields, essential=True))
                if wire(lines) <= cap:
                    break
        if wire(lines) > cap:
            # No decoder should mistake a size-limited report for complete data.
            fields.pop("slot30", None)
            snapshot = fields.get("fleet")
            if snapshot:
                groups = {}
                for group, data in snapshot["groups"].items():
                    groups[group] = {
                        key: data[key]
                        for key in (
                            "latency200",
                            "phase_status",
                            "stages",
                            "stage_classes",
                            "shadow_accuracy",
                            "box_compared",
                            "box_diff_share",
                            "prefetch",
                            "http200_slot_bins_packed",
                        )
                    }
                    groups[group]["slots"] = resource_slots(data)
                    groups[group]["totals"] = {
                        key: value
                        for key, value in data["totals"].items()
                        if key.startswith("r.")
                        or key
                        in (
                            "arrivals",
                            "s200",
                            "s503",
                            "s4xx",
                            "sother",
                            "shadow.skipped_large",
                            "shadow.above_either",
                        )
                    }
                fields["fleet"] = {
                    key: snapshot[key]
                    for key in (
                        "tasks",
                        "missing",
                        "stale",
                        "last_seen_unix",
                        "stale_at_unix",
                        "expired",
                        "origin_unix",
                        "origin_estimated",
                        "as_of_unix",
                        "peer_observations",
                        "target_observations",
                    )
                }
                fields["fleet"].update(partial=True, groups=groups)
            elif "slot30" in original:
                fields.update(
                    task=original.get("task", self.fleet.task),
                    slot30_packed=resource_slots(original["slot30"]),
                    stage_classes=original.get("stage_classes", {}),
                )
            fields["evidence"] = True
            fields["history_omitted"] = True
            lines = render("aggregate", fields.copy())
        if wire(lines) > cap:
            snapshot = fields.get("fleet")
            if snapshot is None and "slot30_packed" in fields:
                lean = {
                    k: fields[k]
                    for k in (
                        "evidence",
                        "task",
                        "group_id",
                        "final",
                        "drain_copy",
                        "end_unix",
                        "received",
                        "http_status",
                        "latency200",
                        "phase_status",
                        "phase_origin_unix",
                        "sigterm_unix",
                        "start_unix",
                        "throughput_200_rps",
                        "slot30_packed",
                        "history_omitted",
                    )
                    if k in fields
                }
                lean["stage_table_v1"] = stage_table(fields)
                for k in ("http200_bins", "http200_phase_bins", "http200_slot_bins_packed"):
                    if k in fields:
                        lean[k] = fields[k]
                if "shadow" in fields:
                    lean["shadow"] = {
                        k: fields["shadow"].get(k, 0)
                        for k in (
                            "compared",
                            "above_either",
                            "above_2d",
                            "above_3d",
                            "skipped_large",
                        )
                    }
                    lean["shadow"]["matched"] = (
                        lean["shadow"]["compared"] - lean["shadow"]["above_either"]
                    )
                lines = render("aggregate", lean)
                if wire(lines) <= cap:
                    return lines, wire(lines)
                # A terminal record is the only evidence if the store is down.
                # Coarsen mergeable latency buckets before giving up slot counts.
                for stride in (16, 32, 64, 128):
                    if "http200_slot_bins" in original:
                        lean["http200_slot_bins_packed"] = slot_bins(
                            original["slot30"]["unix"], original["http200_slot_bins"], stride
                        )
                    for k in ("http200_bins", "http200_phase_bins"):
                        lean.pop(k, None)  # Derivable from the retained slot histograms.
                    lines = render("aggregate", lean.copy())
                    if wire(lines) <= cap:
                        return lines, wire(lines)
                for incident in (True, False):
                    lean.pop("http200_slot_bins_packed", None)
                    lean["http200_bin_stride"] = 32
                    lean["http200_bins"] = coarsen(original.get("http200_bins", {}), 32)
                    lean["http200_phase_bins"] = [
                        coarsen(b, 32) for b in original.get("http200_phase_bins", ())
                    ]
                    lean["slot30_packed"] = resource_slots(original["slot30"], True, incident)
                    lean["omitted"] = ["slot_latency"] + ([] if incident else ["slot_traffic"])
                    lines = render("aggregate", lean.copy())
                    if wire(lines) <= cap:
                        return lines, wire(lines)
                # In a dense multi-batch history, one task's integer columns can
                # exceed the entire wire allocation. Keep exact lifetime totals,
                # and try contiguous ranges of decreasing length before falling
                # back to totals only. The two TERM copies prefer opposite ends.
                src = original["slot30"]
                all_utc = src["unix"]
                tiny = {
                    k: lean[k]
                    for k in (
                        "task",
                        "group_id",
                        "final",
                        "start_unix",
                        "sigterm_unix",
                        "drain_copy",
                        "end_unix",
                        "phase_status",
                        "http_status",
                        "phase_origin_unix",
                        "stage_table_v1",
                        "shadow",
                        "latency200",
                    )
                    if k in lean
                }
                tiny.update(
                    evidence=True,
                    partial=True,
                    latency200_basis="native_histogram",
                    source_slots=len(all_utc),
                    totals={
                        k: sum(v)
                        for k, v in src["columns"].items()
                        if k.startswith(("nvml.", "gpu_us.b", "r."))
                        or k in ("arrivals", "s200", "s503", "shadow.gpu_us", "cycle_us")
                        or (k.startswith("b") and k[1:].isdigit())
                    },
                )
                for length in (len(all_utc), (len(all_utc) + 1) // 2, 16, 8, 2, 0):
                    length = min(length, len(all_utc))
                    start = 0 if original.get("drain_copy") else len(all_utc) - length
                    stop = start + length
                    window = dict(
                        unix=all_utc[start:stop],
                        columns={k: v[start:stop] for k, v in src["columns"].items()},
                    )
                    tiny["slot30_packed"] = resource_slots(window)
                    tiny["http200_slot_bins_packed"] = slot_bins(
                        window["unix"], original.get("http200_slot_bins", {}), 16
                    )
                    tiny["http200_bins"] = coarsen(original.get("http200_bins", {}), 16)
                    tiny["http200_phase_bins"] = [
                        coarsen(b, 16) for b in original.get("http200_phase_bins", ())
                    ]
                    tiny["http200_bin_stride"] = 16
                    lines = render("aggregate", tiny.copy())
                    if wire(lines) <= cap:
                        return lines, wire(lines)
                # Empty slot grids and finer merge bins are optional once the
                # native quantiles and the classified stage table are present.
                tiny.pop("slot30_packed")
                tiny.pop("http200_slot_bins_packed")
                for stride in (32, 64, 128):
                    tiny.update(
                        http200_bins=coarsen(original.get("http200_bins", {}), stride),
                        http200_phase_bins=[
                            coarsen(b, stride) for b in original.get("http200_phase_bins", ())
                        ],
                        http200_bin_stride=stride,
                    )
                    lines = render("aggregate", tiny.copy())
                    if wire(lines) <= cap:
                        return lines, wire(lines)
            if snapshot and all(
                "n" in row
                for group in snapshot.get("groups", {}).values()
                for row in group.get("stages", {}).values()
            ):
                for group in snapshot["groups"].values():
                    group["stage_table_v1"] = stage_table(group)
                    group.pop("stages")
                    group.pop("stage_classes", None)
                lines = render("aggregate", fields.copy())
                if wire(lines) <= cap:
                    return lines, wire(lines)
                # Coarsen success histograms before discarding any incident
                # traffic. Bucket labels remain native upper-bound indices.
                full_groups = snapshot["groups"]
                base_groups = {g: v.copy() for g, v in full_groups.items()}
                for g, v in base_groups.items():
                    data = original["fleet"]["groups"][g]
                    for key in ("cycle_us", "cycle_images", "shadow.gpu_us"):
                        if key in data["totals"]:
                            v["totals"][key] = data["totals"][key]
                for stride in (16, 32, 64, 128):
                    for g, v in base_groups.items():
                        data = original["fleet"]["groups"][g]
                        if data.get("_ok_slots") is not None:
                            v["http200_slot_bins_packed"] = slot_bins(
                                data["unix"], data["_ok_slots"], stride
                            )
                    attempt = {**fields, "fleet": {**snapshot, "groups": base_groups}}
                    trial = render("aggregate", attempt)
                    if wire(trial) <= cap:
                        return trial, wire(trial)
                # Keep incident traffic, latency and the stage tables ahead of
                # duplicate lifetime counts and nonessential samples.
                trimmed = {
                    g: {
                        k: v[k]
                        for k in (
                            "slots",
                            "stage_table_v1",
                            "phase_status",
                            "latency200",
                            "http200_slot_bins_packed",
                        )
                        if k in v
                    }
                    for g, v in base_groups.items()
                }
                for rich in (True, False):
                    for g, v in trimmed.items():
                        data = original["fleet"]["groups"][g]
                        v["slots"] = resource_slots(data, supplemental=rich)
                    trial = render(
                        "aggregate", {**fields, "fleet": {**snapshot, "groups": trimmed}}
                    )
                    if wire(trial) <= cap:
                        return trial, wire(trial)
                for include_rejections in (True, False):
                    for g, v in trimmed.items():
                        data = original["fleet"]["groups"][g]
                        v["slots"] = resource_slots(data, True, False)
                        v["incident"] = incident_evidence(
                            data,
                            data.get("_ok_slots"),
                            snapshot["peer_observations"],
                            snapshot["target_observations"],
                            include_rejections=include_rejections,
                        )
                    trial = render(
                        "aggregate", {**fields, "fleet": {**snapshot, "groups": trimmed}}
                    )
                    if wire(trial) <= cap and all(
                        v["incident"]["slots"]["n"] for v in trimmed.values()
                    ):
                        return trial, wire(trial)
                for reasons, bins, incident in (
                    (True, True, False),
                    (True, False, False),
                    (False, False, False),
                ):
                    for g, v in base_groups.items():
                        v["slots"] = resource_slots(
                            original["fleet"]["groups"][g], reasons, incident
                        )
                        if not bins:
                            v.pop("http200_slot_bins_packed", None)
                        if not reasons:
                            v["totals"] = {
                                k: n for k, n in v["totals"].items() if not k.startswith("r.")
                            }
                    attempt = {
                        **fields,
                        "fleet": {
                            **snapshot,
                            "groups": base_groups,
                            "omitted": ["slot_traffic"]
                            + ([] if bins else ["slot_latency"])
                            + ([] if reasons else ["slot_reasons"]),
                        },
                    }
                    trial = render("aggregate", attempt)
                    if wire(trial) <= cap:
                        return trial, wire(trial)
                # Preserve four complete core series even at a reduced allowance.
                # Record stage tables for as many groups as fit on this copy.
                minimal = {g: {"phase_status": v["phase_status"]} for g, v in full_groups.items()}
                tracking = {k: v for k, v in snapshot.items() if k != "groups"}
                lean = {**fields, "fleet": {**tracking, "groups": minimal}}
                for reasons, bins, incident in (
                    (True, True, True),
                    (True, True, False),
                    (True, False, False),
                    (False, False, False),
                ):
                    lean["fleet"]["omitted"] = [
                        name
                        for enabled, name in (
                            (reasons, "slot_reasons"),
                            (bins, "slot_latency"),
                            (incident, "slot_traffic"),
                        )
                        if not enabled
                    ]
                    for g, v in minimal.items():
                        data = original["fleet"]["groups"][g]
                        v["slots"] = resource_slots(data, reasons, incident)
                        if bins:
                            v["http200_slot_bins_packed"] = base_groups[g].get(
                                "http200_slot_bins_packed"
                            )
                            if (
                                v["http200_slot_bins_packed"] is None
                                and data.get("_ok_slots") is not None
                            ):
                                v["http200_slot_bins_packed"] = slot_bins(
                                    data["unix"], data["_ok_slots"], 32
                                )
                        else:
                            v.pop("http200_slot_bins_packed", None)
                            if data.get("_ok_slots") is not None:
                                v["http200_bin_stride"] = 32
                                v["http200_phase_bins"] = [
                                    coarsen(b, 32)
                                    for b in phase_bins(data["_ok_slots"], snapshot["origin_unix"])
                                ]
                    trial = render("aggregate", lean.copy())
                    if wire(trial) <= cap:
                        for include_rejections in (True, False):
                            for g, v in minimal.items():
                                data = original["fleet"]["groups"][g]
                                v["incident"] = incident_evidence(
                                    data,
                                    data.get("_ok_slots"),
                                    snapshot["peer_observations"],
                                    snapshot["target_observations"],
                                    include_rejections=include_rejections,
                                )
                            candidate = render("aggregate", lean.copy())
                            if wire(candidate) <= cap:
                                trial = candidate
                                break
                            for v in minimal.values():
                                v.pop("incident")
                        for g in minimal:
                            minimal[g]["stage_table_v1"] = full_groups[g]["stage_table_v1"]
                            candidate = render("aggregate", lean.copy())
                            if wire(candidate) > cap:
                                del minimal[g]["stage_table_v1"]
                            else:
                                trial = candidate
                        return trial, wire(trial)
                # Dense integer series can exceed a physical budget even after
                # compression. Keep every group's exact totals and identify the
                # temporal slice explicitly. Rotate coverage between reporters.
                for width in (48, 32, 16, 8, 4, 1, 0):
                    dense = {}
                    for g, v in full_groups.items():
                        src = original["fleet"]["groups"][g]
                        utc = src["unix"]
                        chunks = max(1, (len(utc) + max(1, width) - 1) // max(1, width))
                        writers = self.fleet.reporters or GROUPS
                        rank = (
                            writers.index(self.identity["group_id"])
                            if self.identity["group_id"] in writers
                            else 0
                        )
                        chunk = (int(fields.get("end_unix", 0) // 180) + rank) % chunks
                        start, stop = chunk * width, (chunk + 1) * width
                        window = dict(
                            unix=utc[start:stop],
                            columns={k: values[start:stop] for k, values in src["columns"].items()},
                        )
                        dense[g] = dict(
                            slots=resource_slots(window),
                            source_slots=len(utc),
                            phase_status=v["phase_status"],
                            stage_table_v1=v["stage_table_v1"],
                            latency200=v["latency200"],
                            totals={
                                k: n
                                for k, n in src["totals"].items()
                                if k.startswith(("gpu_us.b", "nvml.", "r."))
                                or (k.startswith("b") and k[1:].isdigit())
                                or k in ("arrivals", "s200", "s503", "shadow.gpu_us", "cycle_us")
                            },
                        )
                        dense[g]["incident"] = incident_evidence(
                            src,
                            src.get("_ok_slots"),
                            snapshot["peer_observations"],
                            snapshot["target_observations"],
                            include_rejections=False,
                        )
                        if src.get("_ok_slots") is not None:
                            dense[g]["http200_phase_bins"] = [
                                coarsen(b, 32)
                                for b in phase_bins(src["_ok_slots"], snapshot["origin_unix"])
                            ]
                            dense[g]["http200_bin_stride"] = 32
                    trial = render(
                        "aggregate",
                        {
                            **fields,
                            "fleet": {**tracking, "groups": dense, "slot_ranges_partial": True},
                        },
                    )
                    if wire(trial) <= cap:
                        return trial, wire(trial)
                # Pathological metadata (e.g. an invalid unbounded reason key)
                # can also exceed the allowance. Identify uncovered groups.
                names = sorted(snapshot["groups"])
                writers = self.fleet.reporters or GROUPS
                writer = self.identity["group_id"]
                if names and writer in writers:
                    offset = (
                        writers.index(writer) * ((len(names) + len(writers) - 1) // len(writers))
                        + int(fields.get("end_unix", 0) // 180)
                    ) % len(names)
                    order = names[offset:] + names[:offset]
                    chosen = {}
                    best = None
                    for name in order:
                        candidate = {**chosen, name: snapshot["groups"][name]}
                        chunk = {
                            **snapshot,
                            "groups": candidate,
                            "omitted_groups": sorted(set(names) - candidate.keys()),
                        }
                        trial = render("aggregate", {**fields, "fleet": chunk})
                        if wire(trial) <= cap:
                            chosen, best = candidate, trial
                    if best:
                        return best, wire(best)
            if snapshot:
                tracking = {
                    key: snapshot[key]
                    for key in (
                        "as_of_unix",
                        "last_seen_unix",
                        "stale_at_unix",
                        "stale",
                        "peer_observations",
                        "target_observations",
                    )
                }
                lines = render(
                    "aggregate",
                    dict(
                        fleet=tracking,
                        history_omitted=True,
                        required_incomplete=True,
                        final=False,
                        evidence=True,
                    ),
                )
                if wire(lines) <= cap:
                    return lines, wire(lines)
            lines = [
                encode(
                    dict(
                        event="aggregate",
                        group_id=self.identity["group_id"],
                        final=fields.get("final", False),
                        history_omitted=True,
                        required_incomplete=True,
                    )
                )
            ]
        return lines, wire(lines)

    async def bounded_snapshot(self, fields, cap, lane=None):
        # Reserve on the event loop before yielding to the compressor. Another
        # publisher can only spend the remaining allowance while this one runs.
        if lane and cap > self.available(lane):
            return False
        reservation = [time.monotonic(), cap]
        if lane:
            self.log_bytes[lane].append(reservation)
        try:
            lines, wire_size = await asyncio.to_thread(self.snapshot_lines, fields, cap)
        except BaseException:
            reservation[1] = 0
            raise
        reservation[1] = wire_size
        if fields.get("final") or fields.get("drain_copy"):
            return await self.final_lines(lines)
        complete = True
        for line in lines:
            written = await self.write_line("aggregate", line, None)
            if written is False:
                complete = False
        return complete

    async def publish(self, depth, final=False, drain_copy=False):
        if final:
            await self.collect_gpu_times()
        own = self.summary(depth, final)
        own["task"] = self.fleet.task
        classes = self.class_bins()
        own["stage_classes"] = stage_stats(classes)
        by_slot = {utc: dict(counts) for utc, counts in self.slots.ok_hist.items()}
        ack = self.fleet.submit(
            {
                **own,
                "stage_bins": {k: h.bins.copy() for k, h in self.stage_hist.items()},
                "class_bins": classes,
                "http200_bins": dict(self.slots.ok_total),
                "http200_slot_bins": by_slot,
            }
        )
        if final and ack is not None:
            until = time.monotonic() + 0.8
            while not ack.is_set() and time.monotonic() < until:
                await asyncio.sleep(0.025)
        group = self.identity["group_id"]
        if group not in GROUPS:
            await self.event("aggregate", **own)
            return
        writers = self.fleet.reporters or GROUPS
        own.update(
            http200_bins=dict(self.slots.ok_total),
            http200_phase_bins=phase_bins(by_slot, own["phase_origin_unix"]),
            http200_slot_bins=by_slot,
            drain_copy=drain_copy,
        )
        if final or drain_copy:
            shared_lane = "fleet" if group in writers else None
            cap = 3400
            if shared_lane:
                cap = min(cap, self.available(shared_lane) // (2 if drain_copy else 1))
            record = {**own, "store": self.fleet.status}
            await self.bounded_snapshot(record, cap, shared_lane)
            return
        # Eight fixed tasks retain local evidence even when a reporter can
        # write to the store but cannot query it. Peers cannot detect that
        # asymmetric failure from a successful PutItem of their own snapshot.
        cadence = 90 if len(writers) == 1 else 180
        offset = (
            writers.index(group) * cadence / len(writers)
            if group in writers
            else GROUPS.index(group) * cadence / len(GROUPS)
        )
        period = int((own["end_unix"] + offset) // cadence)
        if self.fleet_period is None or period > self.fleet_period:
            # An immediate, off-grid first report consumes the next scheduled
            # allowance. Otherwise a restart can spend two copies back-to-back.
            first_off_grid = self.fleet_period is None and (
                (own["end_unix"] + offset) % cadence >= self.interval
            )
            copies = (360 + cadence - 1) // cadence
            lane = "fleet" if group in writers else "local"
            cap = (
                FLEET_PERIODIC_BYTES // (2 * len(writers) * copies)
                if lane == "fleet"
                else 6800 // copies
            )
            healthy = self.fleet.status == "ok" and self.fleet.result is not None
            if not healthy:
                cap = min(cap, 3400)
            if (
                self.fleet_publishing
                or self.available(lane) - (6800 if lane == "fleet" else 0) < cap
            ):
                return
            if group in self.fleet.reporters and healthy:
                snapshot = self.fleet.result
                if self.fleet.status != "ok" or own["end_unix"] - snapshot["as_of_unix"] > 90:
                    snapshot = {**snapshot, "partial": True, "store_stale": True}
                record = dict(
                    fleet=snapshot,
                    final=False,
                    store=self.fleet.status,
                    end_unix=own["end_unix"],
                )
            else:
                record = {**own, "store": self.fleet.status}
            self.fleet_publishing = True
            try:
                if await self.bounded_snapshot(record, cap, lane):
                    self.fleet_period = period + int(first_off_grid)
            finally:
                self.fleet_publishing = False
        else:
            line = encode(
                dict(
                    event="aggregate",
                    group_id=group,
                    received=own["received"],
                    **(
                        {
                            "mode": own["overload"]["mode"],
                            "switch_at": own["overload"]["changed_monotonic_s"],
                            "switches": own["overload"]["transition_count"],
                            "dwell_s": own["overload"]["dwell_s"],
                        }
                        if self.overload is not None
                        else {}
                    ),
                    ok=self.statuses["200"],
                    ok_ms=[own["latency200"][k] for k in ("p50_ms", "p95_ms", "p99_ms")],
                    store=self.fleet.status,
                )
            )
            if self.reserve("routine", len(line) + 65 + DROP_NOTICE_BYTES):
                await self.write_line("aggregate", line, None)

    def queue_changed(self, depth, now):
        if self.overload is not None:
            self.overload.depth_changed(depth, now)
        self.advance_class(now)
        self.class_busy |= depth >= self.queue_limit
        self.aggregate.queue_changed(depth, now)
        self.slots.queue(now, depth)

    def model_batch(self, number, start, events=None):
        self.model_runs[number] += 1
        self.slots.add(start, "b" + str(number))
        if events:
            self.gpu_events.append((number, start, *events))
            if len(self.gpu_events) > 512:
                self.gpu_events.popleft()
                self.error("timing", "GPUEventBacklog")

    async def collect_gpu_times(self):
        if not self.gpu_events:
            return
        entries = tuple(self.gpu_events)

        def read():
            results = []
            for entry in entries:
                _, _, first, end = entry
                try:
                    if not end.query():
                        break
                    ms = first.elapsed_time(end)
                except Exception:
                    ms = None
                results.append((entry, ms))
            return results

        for entry, ms in await self.cuda_reader.call(read, 0.1) or ():
            if not self.gpu_events or self.gpu_events[0] is not entry:
                continue
            self.gpu_events.popleft()
            n, start, _, _ = entry
            if ms is None:
                self.error("timing", "GPUEvent")
            else:
                self.gpu_by_batch[n] += ms
                self.slots.add(start, "gpu_us.b" + str(n), ms * 1000)

    def error(self, location, kind):
        key = f"{location}.{kind[:40]}"
        self.slots.add(time.monotonic(), "errors")
        self.error_counts[
            key if key in self.error_counts or len(self.error_counts) < 12 else "other"
        ] += 1

    def guard_observe(self, now, eligible, rerun):
        self.guard_eligible += eligible
        self.guard_rerun += rerun
        self.slots.add(now, "guard.eligible", eligible)
        self.slots.add(now, "guard.rerun", rerun)

    def finished(self, rid, status, span):
        now = time.monotonic()
        if status == 503 and span.get("reason") == "deadline.admission":
            self.advance_class(now)
            self.class_busy = True
        self.statuses[str(status)] += 1
        ms = (now - span["start"]) * 1000
        self.aggregate.finish(now, ms)
        self.slots.finish(now, ms, status, span.get("reason"))

    def summary(self, depth, final=False):
        now = time.monotonic()
        self.advance_class(now)
        self.slots.queue(now, depth)
        slots = self.slots.snapshot()
        origin = self.fleet.origin if self.fleet.origin is not None else self.slots.first_arrival
        phase_status = [[0] * 4 for _ in PHASE_ENDS]
        for index, utc in enumerate(slots["unix"]):
            phase = phase_index(utc, origin)
            if phase is not None:
                for j, name in enumerate(STATUS_CLASSES):
                    if name in slots["columns"]:
                        phase_status[phase][j] += slots["columns"][name][index]
        return dict(
            **({"overload": self.overload.snapshot(now)} if self.overload is not None else {}),
            **(
                {
                    "guard": guard_summary(
                        self.guard_eligible, self.guard_rerun, slots["unix"], slots["columns"]
                    )
                }
                if self.overload is not None or self.guard_eligible
                else {}
            ),
            phase_origin_unix=origin,
            phase_origin_estimated=self.fleet.origin is None,
            phase_status=phase_status,
            expired_slots=slots["expired"],
            latency200=dict(
                **latency_stats(self.slots.ok_total),
                phases=[latency_stats(b) for b in phase_bins(self.slots.ok_hist, origin)],
            ),
            dropped_log_lines=self.dropped_lines,
            start_monotonic=self.aggregate.start,
            sigterm_unix=self.sigterm_unix,
            slot30=slots,
            throughput_200_rps=round(
                self.statuses["200"] / max(now - self.aggregate.start, 1e-6), 3
            ),
            **(
                {"prefetch": dict(self.prefetch_counts)} if self.prefetch_counts is not None else {}
            ),
            model_runs=dict(self.model_runs),
            gpu_stream_ms_by_batch={k: round(v, 2) for k, v in self.gpu_by_batch.items()},
            gpu_events_pending=len(self.gpu_events),
            **self.aggregate.snapshot(time.monotonic(), depth, final),
            group_id=self.identity["group_id"],
            backend=self.backend,
            end_unix=round(time.time(), 3),
            final=final,
            received=sum(self.aggregate.counts),
            cancelled=self.cancelled,
            http_status=dict(self.statuses),
            shadow={
                **self.shadow,
                "above_either": self.shadow.get("above_either", 0),
                "matched": self.shadow["compared"] - self.shadow.get("above_either", 0),
                **(
                    {"box_cases": list(self.shadow["box_cases"])}
                    if "box_cases" in self.shadow
                    else {}
                ),
            },
            rejected_all_by_reason=dict(self.rejected + self.http_errors),
            errors_by_location_type=dict(self.error_counts),
            timeouts=dict(self.timeouts),
            gpu_busy_est_ms=round(self.gpu_busy_ms) if self.gpu_covered_ms else None,
            gpu_sampled_ms=round(self.gpu_covered_ms),
            stages={
                k: dict(
                    n=sum(h.bins), total_us=round(self.stage_ms[k] * 1000), p50_ms=q[0], p95_ms=q[1]
                )
                for k, h in self.stage_hist.items()
                if (q := h.percentiles())[0] is not None
            },
            stage_wall_ms={k: round(v) for k, v in self.stage_ms.items()},
            **self.resource,
        )

    async def report(self, queue):
        last = self.aggregate.start
        due = last + self.interval
        while True:
            tick = time.monotonic()
            await asyncio.sleep(1)
            self.stage_observe("loop_lag", max(0, (time.monotonic() - tick - 1) * 1000))
            self.resource = await self.sampler.call(self.resources.sample, 0.2) or {}
            now = time.monotonic()
            await self.collect_gpu_times()
            gpu = self.resource.get("gpu")
            if gpu and now - last <= 2:
                dt_ms = (now - last) * 1000
                self.slots.add(now, "nvml.covered_ms", dt_ms)
                self.slots.add(now, "nvml.busy_ms", dt_ms * gpu["utilization_pct"] / 100)
                self.gpu_covered_ms += dt_ms
                self.gpu_busy_ms += dt_ms * gpu["utilization_pct"] / 100
            last = now
            if now >= due:
                due += (1 + int((now - due) // self.interval)) * self.interval
                await self.publish_safely(len(queue.pending))

    async def publish_safely(self, depth, **fields):
        try:
            await self.publish(depth, **fields)
        except Exception as exc:
            self.error("aggregate", type(exc).__name__)

    def close(self):
        self.cuda_reader.close()
        self.output.close()
        self.sampler.close()
        if self.sampler.pending is None or self.sampler.pending.done():
            self.resources.close()
