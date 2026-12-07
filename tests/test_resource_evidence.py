import base64
import hashlib
import io
import json
import random
import unittest
import zlib
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aggregate import BOUNDS
from fleet import merge, stage_stats, stage_table
from metrics import FLEET_PERIODIC_BYTES, Metrics
from overload_switch import OverloadSwitch


def reassemble(lines):
    pieces = sorted((json.loads(s) for s in lines), key=lambda p: p["part"])
    data = "".join(p["zlib64"] for p in pieces)
    snapshot = hashlib.sha256(data.encode()).hexdigest()[:16]
    assert all(
        (p["part"], p["parts"], p["snapshot_id"]) == (i, len(pieces), snapshot)
        for i, p in enumerate(pieces, 1)
    )
    return json.loads(zlib.decompress(base64.b64decode(data)))


def unpack(slots):
    raw = iter(zlib.decompress(base64.b64decode(slots["delta_z64"])))
    cols = dict(slots["other"])
    for key in slots["keys"]:
        values = []
        prev = 0
        for _ in range(slots["n"]):
            n = shift = 0
            while True:
                byte = next(raw)
                n |= (byte & 127) << shift
                if byte < 128:
                    break
                shift += 7
            prev += -(n // 2) - 1 if n & 1 else n // 2
            values.append(prev)
        cols[key] = values
    assert not list(raw)
    for target, sources in slots.get("predictors", ()):
        cols[target] = [
            v + sum(cols[key][i] * k for key, k in sources) for i, v in enumerate(cols[target])
        ]
    return cols


class ResourceEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_period_retries_full_reservation_after_jitter(self):
        import asyncio
        from collections import deque

        now = [0.0]
        m = Metrics(stream=io.StringIO())
        self.addCleanup(m.close)
        m.identity["group_id"] = m.fleet.group = "G4"
        m.fleet.reporters = ("G3", "G4")
        m.fleet.status = "ok"
        m.fleet.result = merge([], 2040)
        cap = FLEET_PERIODIC_BYTES // 8
        writes = []
        entered, release = asyncio.Event(), asyncio.Event()

        async def delayed(fn, fields, limit):
            entered.set()
            await release.wait()
            return ["line"], limit

        async def capture(*args):
            writes.append(now[0])

        m.write_line = capture
        with (
            patch("metrics.time", SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0])),
            patch("metrics.asyncio.to_thread", side_effect=delayed),
        ):
            now[0] = 2040
            m.log_bytes["fleet"] = deque([[1680.15, cap], [1860.2, cap]])
            await m.publish(0)
            self.assertIsNone(m.fleet_period)
            self.assertFalse(entered.is_set())
            now[0] += 30
            pending = asyncio.create_task(m.publish(0))
            await asyncio.wait_for(entered.wait(), 1)
            self.assertEqual(m.log_bytes["fleet"][-1], [2070, cap])
            await m.publish(0)
            now[0] += 0.02
            release.set()
            await pending
            self.assertEqual(writes, [2070.02])
            self.assertIsNotNone(m.fleet_period)

    async def test_37_minute_reporter_jitter_does_not_spend_a_period_on_an_empty_copy(self):
        now = [0.0]
        seen = {"G3": [], "G4": []}
        replicas = [Metrics(stream=io.StringIO()), Metrics(stream=io.StringIO())]
        for group, m in zip(seen, replicas):
            self.addCleanup(m.close)
            m.identity["group_id"] = group
            m.fleet.reporters = ("G3", "G4")
            m.fleet.result = merge([], 0)
            m.fleet.status = "ok"

            async def write(event, line, _, group=group):
                if line == "part":
                    seen[group].append(now[0])
                    now[0] += 0.5

            m.write_line = write

        async def compress(fn, fields, cap):
            now[0] += 0.02
            self.assertEqual(cap, FLEET_PERIODIC_BYTES // 8)
            return ["part"] * 4, cap

        with (
            patch("metrics.time", SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0])),
            patch("metrics.asyncio.to_thread", side_effect=compress),
        ):
            for t in range(0, 2221, 30):
                for i, m in enumerate(replicas):
                    now[0] = t + (0.15 if t < 1860 else 0.01) + 0.01 * i
                    await m.publish(0)
        self.assertTrue(all(any(2040 <= t < 2220 for t in times) for times in seen.values()))

    def test_force_loss_observation_range_and_replacement_are_distinct(self):
        from test_fleet import task

        def row(name, end, boot, term=None):
            data = task("G3", end, term is not None)
            data.update(start_unix=boot, sigterm_unix=term)
            return dict(task_id=name, version=1, data=data)

        dead = row("old", 99, 0)
        report = merge([dead, row("survivor", 100, 2)], 100)
        report = merge([dead, row("survivor", 211, 2)], 211, previous=report)
        report = merge([dead, row("survivor", 240, 2), row("new", 238, 220)], 240, previous=report)
        self.assertEqual(report["target_observations"], [[90, 2], [210, 1], [240, 2]])
        self.assertEqual(
            report["peer_observations"]["old"],
            dict(group_id="G3", boot_unix=0, est_lo=99, est_hi=211),
        )
        self.assertEqual(report["peer_observations"]["new"]["boot_unix"], 220)
        report = merge([row("new", 250, 220, 249)], 250, previous=report)
        self.assertEqual(report["peer_observations"]["old"]["est_hi"], 211)
        self.assertEqual(report["peer_observations"]["new"]["sigterm_exact_unix"], 249)

    async def test_periodic_snapshot_exception_does_not_stop_sampling(self):
        import asyncio

        m = Metrics(stream=io.StringIO(), interval=1)
        self.addCleanup(m.close)
        now = [m.aggregate.start]

        def tick(_):
            now[0] += 1

        m.publish = AsyncMock(side_effect=[ValueError("snapshot"), asyncio.CancelledError()])
        m.sampler.call = AsyncMock(return_value={})
        with (
            patch("metrics.time", SimpleNamespace(monotonic=lambda: now[0])),
            patch("metrics.asyncio.sleep", new=AsyncMock(side_effect=tick)),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await m.report(SimpleNamespace(pending=[]))
        self.assertEqual(m.publish.await_count, 2)
        self.assertEqual(m.sampler.call.await_count, 2)
        self.assertEqual(m.error_counts["aggregate.ValueError"], 1)

    def test_compaction_uses_spare_bytes_for_supplemental_evidence(self):
        from test_fleet import task

        data = task("G3")
        data.update(
            machine={"affinity": 4},
            cpu_pct_hist={"process": {"80": 4}},
            shadow={"box_cases": [{"unix": 90, "seq": 1}]},
            http200_bins={56: 3},
            http200_slot_bins={90: {56: 1}, 120: {56: 2}},
        )
        data["slot30"]["columns"].update({"r.evicted": [0, 2], "cycle_us": [100, 200]})
        report = merge([dict(task_id="t", version=1, data=data)], 122)
        m = Metrics(stream=io.StringIO())
        self.addCleanup(m.close)
        lines, size = m.snapshot_lines(dict(fleet=report, final=False, end_unix=122), 5566)
        result = reassemble(lines)["fleet"]
        g = result["groups"]["G3"]
        self.assertLessEqual(size, 5566)
        self.assertEqual(result["machines"]["t"]["cpu_pct_p50_p95"]["process"], [80, 80])
        self.assertEqual(g["box_cases"][0]["seq"], 1)
        self.assertEqual(g["timing_totals"]["cycle_us"], 300)
        self.assertEqual(g["timing_totals"]["shadow.gpu_us"], 7)

    async def test_late_pressure_classifies_the_entire_local_slot(self):
        m = Metrics(stream=io.StringIO())
        self.addCleanup(m.close)
        m.slots.shift = 0
        for t, ms in ((1, 4), (29, 8), (32, 2), (61, 16)):
            with patch("metrics.time.monotonic", return_value=t):
                m.stage_observe("pose", ms)
                if t == 29:
                    m.queue_changed(m.queue_limit, t)
                    m.queue_changed(0, t + 0.1)
                if t == 61:
                    m.finished("x", 503, {"start": t, "reason": "deadline.admission"})
        classes = stage_stats(m.class_bins())
        self.assertEqual(
            classes["saturated"]["pose"], dict(n=3, total_us=28000, p50_ms=8, p95_ms=16)
        )
        self.assertEqual(classes["non_saturated"]["pose"]["total_us"], 2000)

    async def test_74_slots_and_360_second_budget_on_publish_path(self):
        await self.replay_window(switch=False)

    async def test_switch_and_guard_in_74_slot_recovery_and_byte_budget(self):
        await self.replay_window(switch=True)

    async def replay_window(self, switch):
        rng = random.Random(1729)
        group_batches = (4, 1, 1, 8)
        replicas, items = [], []
        now = [0]
        with (
            patch("metrics.time", SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0])),
            patch.dict("os.environ", {"FLEET_REPORTER_GROUPS": "G3,G4"}),
        ):
            for i in range(8):
                now[0] = 0
                m = Metrics(stream=io.StringIO())
                self.addCleanup(m.close)
                group, batch = f"G{i // 2 + 1}", group_batches[i // 2]
                m.identity["group_id"] = m.fleet.group = group
                m.fleet.task = f"{i:032x}"
                m.queue_limit = batch
                replicas.append(m)
                if switch:
                    q = max(2, batch)
                    m.overload = OverloadSwitch(12, 0, batch_size=batch, queue_limit=q)
                    m.overload.depth_changed(q, 0)
                    self.assertEqual(m.overload.select(5), "overload")
                    m.overload.depth_changed(0, 5)
                    self.assertEqual(m.overload.select(20), "fp32")
                for k in range(74):
                    now[0] = k * 30 + 5
                    rate = (6, 63, 625, 6250, 22500, 8)[sum(k >= x for x in (14, 32, 42, 52, 62))]
                    n = max(1, round(rng.gauss(rate, rate**0.5)))
                    ok = min(n, rng.randint(300, 480) if batch != 8 else rng.randint(450, 750))
                    m.slots.add(now[0], "arrivals", n)
                    if switch and group == "G4" and 42 <= k < 62:
                        m.guard_observe(now[0], ok, k % 7)
                    m.statuses.update({"200": ok, "503": n - ok})
                    m.slots.add(now[0], "s200", ok)
                    m.slots.add(now[0], "s503", n - ok)
                    if n > ok:
                        m.slots.add(now[0], "r.evicted", n - ok)
                        m.queue_changed(batch, now[0])
                        m.queue_changed(0, now[0] + 0.1)
                    hist = Counter({rng.randrange(30, 85): ok})
                    m.slots.ok_hist[k * 30] = hist
                    m.slots.ok_total.update(hist)
                    for name, value in {
                        f"b{batch}": max(1, ok // batch),
                        f"gpu_us.b{batch}": ok * rng.randint(40000, 80000),
                        "cycle_us": ok * rng.randint(45000, 90000),
                        "cycle_images": ok,
                        "nvml.covered_ms": 30000,
                        "nvml.busy_ms": rng.randrange(20000, 29000),
                        "shadow.compared": min(ok, 15),
                        "shadow.gpu_us": min(ok, 15) * 78000,
                    }.items():
                        m.slots.add(now[0], name, value)
                    for name in m.stage_hist:
                        m.stage_observe(name, rng.uniform(0.5, 120))
                m.shadow["box_cases"] = [
                    dict(
                        seq=j,
                        unix=2220 - j,
                        main=([1, 2, 3, 4], rng.random()),
                        ref=([5, 6, 7, 8], rng.random()),
                    )
                    for j in range(20)
                ]
                data = m.summary(0)
                data.update(
                    class_bins=m.class_bins(),
                    stage_bins={k: h.bins for k, h in m.stage_hist.items()},
                    http200_bins=m.slots.ok_total,
                    http200_slot_bins=m.slots.ok_hist,
                )
                items.append(dict(task_id=m.fleet.task, version=1, data=data))
            merged = merge(items, 2220)
            await self.check_dense_and_replacement(replicas, items, now)
            for cap in (5566, 10650):
                m = replicas[4]
                lines, byte_count = m.snapshot_lines(
                    {"fleet": merged, "final": False, "end_unix": 2220}, cap
                )
                decoded = reassemble(lines)
                self.assertLessEqual(byte_count, cap)
                groups = decoded["fleet"]["groups"]
                if switch:
                    self.assertEqual(set(decoded["precision_v1"]), set(groups))
                    for name, evidence in decoded["precision_v1"].items():
                        for task in evidence["tasks"].values():
                            self.assertEqual(task["mode"], "fp32")
                            self.assertEqual(task["switch_ms"], [5000, 15000])
                            self.assertEqual(task["transition_count"], 2)
                        guard = merged["groups"][name]["guard"]
                        self.assertEqual(evidence["guard"]["f"], guard["f"])
                        if guard["slots"]:
                            series = unpack(evidence["guard"]["slots"])
                            self.assertEqual(series["rerun"], [row[2] for row in guard["slots"]])
                            self.assertEqual(series["eligible"], [row[1] for row in guard["slots"]])
                print(
                    "fleet evidence at cap",
                    cap,
                    "wire",
                    byte_count,
                    "groups",
                    list(groups),
                    "omitted",
                    decoded["fleet"].get("omitted"),
                )
                self.assertEqual(groups.keys(), merged["groups"].keys())
                for g, v in groups.items():
                    if cap == 5566:
                        self.check_core_columns(unpack(v["slots"]), merged["groups"][g])
                    else:
                        self.check_resource(v.get("slots"), merged["groups"][g], v)
                    self.assertEqual(v["phase_status"], merged["groups"][g]["phase_status"])
            for available in (True, False):
                reports = []
                for m in replicas:
                    m.log_bytes["fleet"].clear()
                    m.log_bytes["routine"].clear()
                    m.fleet_period = None
                    m.fleet.status = "ok" if available else "off"
                    m.fleet.result = merged if available else None
                for offset in range(0, 360, 30):
                    now[0] = 2220 + offset
                    for i, m in enumerate(replicas):
                        survivor = i in (4, 6)
                        if offset and not survivor:
                            continue
                        for ending in (False,) if survivor else (False, True):
                            lines = []

                            async def write(event, line, condition):
                                lines.append(line)

                            m.write_line = write
                            await m.publish(0, final=ending, drain_copy=not survivor and not ending)
                            if not lines:
                                continue
                            reports.append((offset, lines))
                            if "zlib64" not in json.loads(lines[0]):
                                self.assertTrue(survivor)
                                self.assertIn("ok_ms", json.loads(lines[0]))
                                continue
                            report = reassemble(lines)
                            if "fleet" in report:
                                groups = report["fleet"]["groups"]
                                self.assertEqual(
                                    set(groups),
                                    set(merged["groups"]),
                                    (
                                        offset,
                                        i,
                                        sum(len(s) + 65 for s in lines),
                                        m.available("fleet"),
                                        report["fleet"].get("omitted_groups"),
                                    ),
                                )
                                for group, g in groups.items():
                                    source = merged["groups"][group]
                                    self.assertEqual(g["phase_status"], source["phase_status"])
                                    self.assertEqual(g["latency200"], source["latency200"])
                                    self.check_resource(g.get("slots"), source, g)
                            else:
                                source = items[i]["data"]
                                self.check_resource(
                                    report.get("slot30_packed"),
                                    {**source["slot30"], "stages": source["stages"]},
                                    report,
                                    stage_stats(source["class_bins"]),
                                )
                size = sum(len(s) + 65 for _, lines in reports for s in lines) + 16 * 464
                count = sum(len(lines) for _, lines in reports) + 16
                print(f"74-slot 8-to-2 replay DDB={available}: {size} wire bytes, {count} lines")
                self.assertLessEqual(size, 150000)
                self.assertLess(count, 1000)
                self.assertGreaterEqual(
                    sum(t >= 180 and "zlib64" in json.loads(lines[0]) for t, lines in reports), 2
                )

    async def check_dense_and_replacement(self, replicas, items, now):
        rng = random.Random(291)
        dense = deepcopy(items)
        for i, row in enumerate(dense):
            data = row["data"]
            data.update(start_unix=-10 + i, end_unix=2100 if i == 4 else 2220)
            data["machine"] = {"affinity": 4, "quota_vcpu": 3}
            replicas[i].shadow.update(compared=50 + i, above_either=i, above_2d=i, above_3d=0)
            for b in range(1, (4, 1, 1, 8)[i // 2] + 1):
                cols = data["slot30"]["columns"]
                cols["b" + str(b)] = [rng.randrange(1, 50) for _ in range(74)]
                cols["gpu_us.b" + str(b)] = [
                    v * rng.randrange(30000, 80000) for v in cols["b" + str(b)]
                ]
        before = merge(dense, 2100)
        replacement = deepcopy(dense[4])
        replacement["task_id"] = "replacement"
        replacement["data"].update(start_unix=2150, end_unix=2220)
        after = merge([*dense, replacement], 2220, previous=before)
        self.assertEqual(after["peer_observations"][dense[4]["task_id"]]["est_lo"], 2100)
        m = replicas[4]
        lines, wire = m.snapshot_lines(
            dict(fleet=after, final=False, end_unix=2220), FLEET_PERIODIC_BYTES // 8
        )
        packet = reassemble(lines)["fleet"]
        self.assertEqual(packet["target_observations"], after["target_observations"])
        self.assertEqual(packet["groups"].keys(), after["groups"].keys())
        for name, group in packet["groups"].items():
            src = after["groups"][name]
            incident = group.get("incident", group)
            location = incident.get("slots")
            window = unpack(location) if location else {"unix": group["unix"], **group["columns"]}
            hist = incident.get("http200_slot_bins_packed")
            self.assertIsNotNone(hist, (name, group.keys(), packet.get("omitted"), wire))
            decoded = unpack(hist)
            for t in (2070, 2100, 2130, 2160, 2190):
                pos = window["unix"].index(t)
                i = src["unix"].index(t)
                self.assertEqual(window["s200"][pos], src["columns"]["s200"][i])
                self.assertEqual(window["r.evicted"][pos], src["columns"]["r.evicted"][i])
                col = decoded["unix"].index(t)
                self.assertEqual(
                    sum(v[col] for k, v in decoded.items() if k != "unix"),
                    src["columns"]["s200"][i],
                )
        for m, raw in ((replicas[0], dense[0]["data"]), (replicas[-1], dense[-1]["data"])):
            for drain in (True, False):
                record = {
                    **raw,
                    "stage_classes": stage_stats(raw["class_bins"]),
                    "store": "off",
                    "final": not drain,
                    "drain_copy": drain,
                    "task": m.fleet.task,
                    "sigterm_unix": 2210,
                    "http200_phase_bins": [raw["http200_bins"]],
                }
                lines, size = m.snapshot_lines(record, 3400)
                result = reassemble(lines)
                self.assertLessEqual(size, 3400)
                self.assertFalse(result.get("required_incomplete"))
                self.assertEqual(result["sigterm_unix"], 2210)
                self.assertEqual(result["phase_status"], raw["phase_status"])
                restored = unpack(result["slot30_packed"])
                self.assertIn("r.evicted", restored)
                if "http200_bins" in result:
                    self.assertEqual(
                        sum(result["http200_bins"].values()), sum(raw["http200_bins"].values())
                    )
                else:
                    bins = unpack(result["http200_slot_bins_packed"])
                    self.assertEqual(
                        sum(sum(values) for k, values in bins.items() if k != "unix"),
                        sum(raw["http200_bins"].values()),
                    )
                for key in ("gpu_us.b1", "b1", "nvml.busy_ms", "nvml.covered_ms"):
                    expected = raw["slot30"]["columns"][key]
                    if len(restored["unix"]) < 74:
                        self.assertEqual(result["totals"][key], sum(expected))
                    self.assertEqual(restored[key], [expected[t // 30] for t in restored["unix"]])
        saved_rows = [m.slots.rows for m in replicas]
        for m, row in zip(replicas, dense):
            data = row["data"]["slot30"]
            m.slots.rows = {
                utc: Counter({k: values[j] for k, values in data["columns"].items()})
                for j, utc in enumerate(data["unix"])
            }
        for replace, mode in (
            (False, "ok"),
            (True, "ok"),
            (False, "off"),
            (True, "off"),
            (True, "query"),
        ):
            reports = []
            own_periodic = set()
            finals = set()
            newcomer = Metrics(stream=io.StringIO())
            self.addCleanup(newcomer.close)
            newcomer.identity["group_id"] = newcomer.fleet.group = "G3"
            all_m = [*replicas, newcomer]
            for m in all_m:
                m.log_bytes["fleet"].clear()
                m.log_bytes["routine"].clear()
                m.log_bytes["local"].clear()
                m.fleet_period = None
                reporter = m.identity["group_id"] in m.fleet.reporters
                m.fleet.status = (
                    "ok" if mode == "ok" or (mode == "query" and not reporter) else "OSError"
                )
                m.fleet.result = (
                    (after if replace else before) if mode == "ok" and reporter else None
                )

            async def capture(event, line, _):
                reports.append(line)

            for off in range(0, 360, 30):
                now[0] = 2220 + off
                for i, m in enumerate(all_m):
                    if i == 8 and (not replace or off < 210) or i == 4 and replace and off >= 210:
                        continue
                    m.write_line = capture
                    pos = len(reports)
                    await m.publish(0)
                    if len(reports) > pos and "zlib64" in json.loads(reports[pos]):
                        snapshot = reassemble(reports[pos:])
                        self.assertFalse(snapshot.get("required_incomplete"))
                        if "fleet" not in snapshot:
                            own_periodic.add(i)
                    if off == 330:
                        await m.publish(0, drain_copy=True)
                        first = len(reports)
                        await m.publish(0, final=True)
                        final = reassemble(reports[first:])
                        self.assertTrue(final["final"])
                        self.assertNotIn(final["task"], finals)
                        finals.add(final["task"])
                        expected = m.summary(0, final=True)
                        if m.overload is not None:
                            evidence = final["precision_v1"][m.identity["group_id"]]
                            self.assertEqual(evidence["guard"]["f"], expected["guard"]["f"])
                            self.assertEqual(evidence["tasks"][m.fleet.task]["transition_count"], 2)
                        self.assertEqual(final["latency200"], expected["latency200"])
                        if "stage_table_v1" in final:
                            expected["stage_classes"] = stage_stats(m.class_bins())
                            self.assertEqual(final["stage_table_v1"], stage_table(expected))
                        else:
                            self.assertEqual(final["stages"], expected["stages"])
                        for key in ("compared", "matched", "above_either"):
                            self.assertEqual(final["shadow"][key], expected["shadow"][key])
                        wire_slots = (
                            unpack(final["slot30_packed"])
                            if "slot30_packed" in final
                            else final.get("slot30", {}).get("columns", {})
                        )
                        for key, counts in expected["slot30"]["columns"].items():
                            if key.startswith("r."):
                                n = final.get("totals", {}).get(key, sum(wire_slots.get(key, ())))
                                self.assertEqual(n, sum(counts))
            size = sum(len(s) + 65 for s in reports) + 16 * 512 + (2 * 1136 if replace else 0)
            print(
                f"74-slot fixed eight, DDB={mode} replacement={replace}: {size} wire bytes, {len(reports) + 16 + 2 * replace} lines"
            )
            self.assertEqual(len(finals), 8)
            if mode != "ok":
                self.assertEqual(own_periodic, set(range(8 + int(replace))))
            self.assertLessEqual(size, 150000)
            self.assertLess(len(reports) + 18, 1000)
        for m, rows in zip(replicas, saved_rows):
            m.slots.rows = rows

    def check_core_columns(self, cols, source):
        for key, expected in source["columns"].items():
            if key.startswith(("gpu_us.b", "nvml.")) or (key.startswith("b") and key[1:].isdigit()):
                self.assertEqual(cols[key], expected)

    def check_resource(self, packed, source, result, classes=None):
        cols = unpack(packed) if packed else result.get("slot30", result).get("columns", {})
        self.check_core_columns(cols, source)
        expected = classes if classes is not None else source["stage_classes"]
        if "stage_table_v1" in result:
            table = result["stage_table_v1"]
            rows = iter(table["rows"])
            quantiles = [round(b, 2) for b in BOUNDS] + [">65536"]
            for group in (source["stages"], expected["saturated"], expected["non_saturated"]):
                restored = {}
                for name in table["names"]:
                    count, total, p50, p95 = next(rows)
                    if count:
                        restored[name] = dict(
                            n=count, total_us=total, p50_ms=quantiles[p50], p95_ms=quantiles[p95]
                        )
                self.assertEqual(restored, group)
            self.assertEqual(list(rows), [])
        else:
            self.assertEqual(result["stage_classes"], expected)
