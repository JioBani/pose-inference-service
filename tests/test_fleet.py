import base64
import io
import json
import random
import threading
import unittest
import zlib
from unittest.mock import Mock, patch

from fleet import Fleet, merge
from metrics import Metrics


def task(group, end=120, final=False):
    return {
        "group_id": group,
        "end_unix": end,
        "final": final,
        "slot30": {
            "unix": [90, 120],
            "columns": {
                "arrivals": [2, 3],
                "s200": [1, 2],
                "b1": [1, 2],
                "gpu_us.b1": [10, 12],
                "shadow.gpu_us": [3, 4],
            },
            "expired": 0,
        },
    }


class FleetTests(unittest.TestCase):
    def test_duplicates_restarts_missing_and_stale(self):
        rows = [dict(task_id=str(i), version=2, data=task("G" + str(i // 2 + 1))) for i in range(8)]
        old = dict(task_id="0", version=1, data=task("G1", end=5))
        latest = merge([*rows, old, rows[0]], 121)
        self.assertEqual(latest["tasks"], 8)
        self.assertFalse(latest["partial"])
        self.assertEqual(latest["groups"]["G1"]["phases"][0]["arrivals"], 10)
        self.assertEqual(latest["groups"]["G2"]["columns"]["gpu_us.b1"], [20, 24])
        self.assertTrue(latest["origin_estimated"])
        self.assertEqual(latest["origin_unix"], 90)
        rows[0]["data"]["final"] = True
        partial = merge(rows[:-1], 250, origin=89)
        self.assertEqual(partial["missing"], {"G4": 1})
        self.assertNotIn("0", partial["stale"])
        self.assertIn("1", partial["stale"])
        self.assertFalse(partial["origin_estimated"])

    def test_abbreviated_snapshot_preserves_last_observation_and_stale_boundary(self):
        import random

        rows = [
            dict(task_id=str(i), version=1, data=task("G1", end=120.5, final=i == 1))
            for i in range(2)
        ]
        self.assertEqual(merge(rows, 211.499)["stale"], [])
        summary = merge(rows, 211.5)
        g = summary["groups"]["G1"]
        # Force the history and group-summary abbreviations independently.
        noise = random.Random(14).randbytes(6000).hex()
        g["columns"]["r." + noise] = [2, 2]
        m = Metrics(stream=io.StringIO())
        for tracking_only in (False, True):
            if tracking_only:
                g["stages"]["pose"] = {"noise": noise}
            lines, size = m.snapshot_lines({"fleet": summary, "final": False}, 1500)
            parts = [json.loads(line) for line in lines]
            report = (
                json.loads(zlib.decompress(base64.b64decode("".join(p["zlib64"] for p in parts))))
                if "zlib64" in parts[0]
                else parts[0]
            )
            self.assertTrue(report["history_omitted"])
            self.assertLessEqual(size, 1500)
            self.assertEqual(report["fleet"]["last_seen_unix"], {"0": 120.5, "1": 120.5})
            self.assertEqual(report["fleet"]["stale_at_unix"], {"0": 211.5, "1": None})
            self.assertEqual(report["fleet"]["stale"], ["0"])
        m.close()

    def test_rates_distinguish_empty_from_observed_agreement(self):
        data = task("G1")
        records = [dict(task_id="id", version=1, data=data)]

        def group():
            return merge(records, 121)["groups"]["G1"]

        self.assertIsNone(group()["box_diff_share"])
        self.assertEqual(group()["box_compared"], 0)
        self.assertIsNone(group()["shadow_accuracy"]["above_either_share"])
        data["slot30"]["columns"].update(
            {"shadow.box_same_kp_ok": [3, 0], "shadow.compared": [3, 0]}
        )
        self.assertEqual((group()["box_compared"], group()["box_diff_share"]), (3, 0.0))
        self.assertEqual(group()["shadow_accuracy"]["above_either_share"], 0.0)

    def test_stage_histograms_merge_samples_before_percentiles(self):
        rows = []
        for i, samples in enumerate(([1.0] * 99, [100.0])):
            local = Metrics(stream=io.StringIO())
            for ms in samples:
                local.stage_observe("pose", ms)
            data = task("G1")
            data["stages"] = local.summary(0)["stages"]
            data["stage_bins"] = {"pose": local.stage_hist["pose"].bins}
            rows.append(dict(task_id=str(i), version=1, data=data))
        result = merge(rows, 121)["groups"]["G1"]["stages"]["pose"]
        self.assertEqual(result, dict(n=100, total_us=199000, p50_ms=1.0, p95_ms=1.0))

    def test_reporter_setting_controls_queries_without_suppressing_put(self):
        for value, expected in (
            (None, ("G2", "G4")),
            ("G3,G4", ("G3", "G4")),
            ("", ()),
            ("G1,G9", ()),
            ("G2,,G4", ()),
            ("G4,G4", ()),
            ("G2, G4", ()),
        ):
            env = {} if value is None else {"FLEET_REPORTER_GROUPS": value}
            with self.subTest(value=value), patch.dict("os.environ", env, clear=True):
                for group in ("G1", "G2", "G3", "G4"):
                    client = Mock()
                    client.query.return_value = {"Items": []}
                    fleet = Fleet("table", "task", group, lambda: client)
                    self.assertEqual(fleet.reporters, expected)
                    fleet.exchange(1, task(group))
                    client.put_item.assert_called_once()
                    self.assertEqual(client.query.called, group in expected)

    def test_instance_type_only_from_task_response(self):
        from telemetry import identity

        for extra in ({}, {"InstanceType": "g6.xlarge"}):
            payload = json.dumps(dict(TaskARN="cluster/task-id", **extra)).encode()
            with (
                patch.dict(
                    "os.environ", {"ECS_CONTAINER_METADATA_URI_V4": "http://unit.invalid/v4"}
                ),
                patch("telemetry.urlopen", return_value=io.BytesIO(payload)) as read,
            ):
                result = identity()
            self.assertEqual(result["instance_type"], extra.get("InstanceType"))
            read.assert_called_once_with("http://unit.invalid/v4/task", timeout=1)

    def test_metadata_backoff_keeps_one_key_and_writes_on_lookup_failure(self):
        client = Mock()
        store = Fleet("table", None, "G1", lambda: client)
        self.assertTrue(store.task.startswith("G1-"))
        self.assertNotEqual(store.task, Fleet("table", None, "G1").task)
        with (
            patch.dict("os.environ", {"ECS_CONTAINER_METADATA_URI_V4": "http://example.invalid"}),
            patch(
                "fleet.identity", side_effect=[RuntimeError(), {}, {"task": "ecs-task"}]
            ) as lookup,
            patch("fleet.time.monotonic", side_effect=[0, 1, 30, 89, 90, 180]),
        ):
            for seq in range(6):
                store.exchange(seq, task("G1"))
        self.assertEqual(lookup.call_count, 3)
        written = [c.kwargs["Item"] for c in client.put_item.call_args_list]
        self.assertEqual(len(written), 6)
        self.assertEqual({i["task_id"]["S"] for i in written}, {store.task})
        rows = [
            dict(
                task_id=store.task,
                version=int(i["version"]["N"]),
                data=json.loads(zlib.decompress(i["payload"]["B"])),
            )
            for i in written
        ]
        self.assertEqual(rows[-1]["data"]["ecs_task_alias"], "ecs-task")
        self.assertEqual(merge(rows, 120)["tasks"], 1)

    def test_http200_group_percentiles_use_samples_and_common_phase_origin(self):
        from slot_history import SlotHistory

        rows = []
        for index, duration, count in [(0, 128, 1), (1, 16, 99)]:
            local = SlotHistory(0, 0)
            local.add(1, "arrivals")
            for _ in range(count):
                local.finish(2, duration, 200, None)
            for _ in range(200):
                local.finish(3, 1, 503, "deadline.execution")
            local.finish(3, 1, 400, None)
            local.finish(3, 1, 500, None)
            local.finish(120, 64, 200, None)
            data = dict(
                task("G1"),
                slot30=local.snapshot(),
                http200_bins=local.ok_total,
                http200_slot_bins=local.ok_hist,
            )
            rows.append(dict(task_id=str(index), version=1, data=json.loads(json.dumps(data))))
        g = merge(rows + [rows[1]], 121, origin=0)["groups"]["G1"]
        ok = g["latency200"]
        self.assertEqual([ok[k] for k in ("n", "p50_ms", "p95_ms", "p99_ms")], [102, 16, 16, 64])
        self.assertEqual(g["phase_status"][:2], [[100, 2, 400, 2], [2, 0, 0, 0]])
        self.assertEqual(ok["phases"][0]["p99_ms"], 16)
        self.assertEqual(ok["phases"][1]["n"], 2)
        self.assertIsNone(ok["phases"][2]["p95_ms"])
        self.assertFalse(ok["missing"])
        self.assertTrue(
            merge([dict(rows[0], data=task("G1"))], 121)["groups"]["G1"]["latency200"]["missing"]
        )

    def test_paginated_query_and_guarded_replace(self):
        client = Mock()
        store = Fleet("table", "task0", "G2", lambda: client)
        store.group = "G1"
        store.exchange(1, task("G1", final=True))
        first = client.put_item.call_args.kwargs["Item"]
        store.group = "G2"
        client.query.side_effect = [
            {"Items": [first], "LastEvaluatedKey": {"task_id": {"S": "task0"}}},
            {"Items": [first]},
        ]
        store.exchange(2, task("G2"))
        self.assertEqual(store.result["tasks"], 1)
        self.assertIn("ExclusiveStartKey", client.query.call_args.kwargs)
        self.assertGreater(
            int(client.put_item.call_args.kwargs["Item"]["version"]["N"]),
            int(first["version"]["N"]),
        )
        self.assertIn("ConditionExpression", client.put_item.call_args.kwargs)

    def test_off_and_slow_unavailable_endpoint(self):
        never = Mock()
        self.assertIsNone(Fleet("", "id", "G2", never).submit(task("G2")))
        never.assert_not_called()
        blocked = threading.Event()
        entered = threading.Event()

        def unavailable():
            entered.set()
            blocked.wait(2)
            raise OSError("offline")

        store = Fleet("table", "id", "G2", unavailable)
        ack = store.submit(task("G2", final=True))
        self.assertTrue(entered.wait(1))
        self.assertFalse(ack.is_set())
        blocked.set()
        self.assertTrue(ack.wait(1))
        self.assertEqual(store.status, "OSError")
        self.assertIsNone(store.result)


class OutputTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_ready_write_cannot_displace_fail_stop(self):
        import asyncio

        entered = threading.Event()
        release = threading.Event()
        stream = io.StringIO()
        m = Metrics(stream=stream)
        self.addCleanup(m.close)

        def ready_now():
            entered.set()
            release.wait(1)
            return False

        ready = asyncio.create_task(m.event("ready", emit_if=ready_now))
        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
        ready.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await ready
        fatal = asyncio.create_task(m.event("fail_stop", health=503))
        await asyncio.sleep(0.15)
        release.set()
        await asyncio.wait_for(fatal, 0.8)
        self.assertEqual(
            [json.loads(line)["event"] for line in stream.getvalue().splitlines()], ["fail_stop"]
        )

    async def test_blocked_stdout_drops_stale_writes_and_limits_recovery(self):
        import asyncio
        import time

        gate = threading.Event()
        completions = []

        class Sink(io.StringIO):
            def write(self, text):
                if text.strip():
                    gate.wait(2)
                    completions.append(time.monotonic())
                return super().write(text)

        stream = Sink()
        m = Metrics(stream=stream)
        try:
            starting = asyncio.create_task(m.event("starting"))
            while not m.output.busy:
                await asyncio.sleep(0.001)
            await m.event("summary")
            ready = asyncio.create_task(m.event("ready", emit_if=lambda: False))
            fatal = asyncio.create_task(m.event("fail_stop"))
            await asyncio.sleep(0.01)
            gate.set()
            await asyncio.gather(starting, ready, fatal)
            await m.event("draining")
            await m.publish(0, final=True)
            rows = [json.loads(line) for line in stream.getvalue().splitlines()]
            self.assertEqual([r["event"] for r in rows[:2]], ["starting", "fail_stop"])
            self.assertEqual(rows[1]["dropped_log_lines_since_last"], 1)
            self.assertGreaterEqual(m.dropped_lines, 2)
            self.assertNotIn("ready", [r["event"] for r in rows])
            last = rows[-1]
            if "zlib64" in last:
                last = json.loads(zlib.decompress(base64.b64decode(last["zlib64"])))
            self.assertTrue(last["final"])
            self.assertLess(len(stream.getvalue()) * 8, 150000)
            self.assertTrue(all(c - a >= 1 for a, c in zip(completions, completions[2:])))
        finally:
            gate.set()
            m.close()

    async def test_four_group_phase_replay_keeps_complete_history(self):
        rng = random.Random(1729)
        items = []
        for i in range(8):
            data = task("G" + str(i // 2 + 1))
            cells = []
            for k in range(74):
                rate = (
                    6
                    if k < 14
                    else 63
                    if k < 32
                    else 625
                    if k < 42
                    else 6250
                    if k < 52
                    else 22500
                    if k < 62
                    else 8
                )
                received = max(0, round(rng.gauss(rate, rate**0.5)))
                success = min(received, rng.randint(305, 390))
                shadow = min(success, rng.randint(40, 75)) if received == success else 0
                cells.append(
                    dict(
                        arrivals=received,
                        s200=success,
                        http200=success,
                        s503=received - success,
                        http503=received - success,
                        b1=success,
                        **{
                            "r.evicted": received - success,
                            "gpu_us.b1": success * rng.randint(68000, 87000),
                            "shadow.gpu_us": shadow * rng.randint(75000, 95000),
                            "shadow.compared": shadow,
                            "shadow.above_either": int(shadow > 60),
                            "queue_ms": rng.randint(18000, 30000) if received > success else 0,
                        },
                    )
                )
            data["slot30"] = dict(
                unix=[30 * k for k in range(74)],
                expired=0,
                columns={key: [r[key] for r in cells] for key in cells[0]},
            )
            items.append(dict(task_id=str(i), version=1, data=data))
        fleet = merge(items, 121)
        m = Metrics(stream=io.StringIO())
        lines = []

        async def collect(event, line, check):
            lines.append(line)

        m.write_line = collect
        await m.bounded_snapshot(dict(fleet=fleet, final=False, store="ok"), 7500)
        import base64
        import zlib

        parts = [json.loads(s) for s in lines]
        packet = json.loads(zlib.decompress(base64.b64decode("".join(p["zlib64"] for p in parts))))
        self.assertFalse(packet.get("history_omitted"))
        self.assertEqual(len(packet["fleet"]["groups"]), 4)
        self.assertLessEqual(sum(len(s) + 1 for s in lines), 7500)

    async def test_quiet_wire_budget_normal_and_unreachable(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        for available in (False, True):
            records = []
            now = [0.0]
            replicas = []
            rows = [
                dict(task_id=str(i), version=1, data=task("G" + str(i // 2 + 1), final=True))
                for i in range(8)
            ]
            merged = merge(rows, 0)

            async def capture(event, line, _):
                records.append((now[0], json.loads(line), len(line) + 65))

            for i in range(8):
                group = rows[i]["data"]["group_id"]
                m = Metrics(stream=io.StringIO())
                m.identity["group_id"] = group
                m.fleet.status = "ok" if available else "off"
                m.write_line = capture
                replicas.append(m)
            with patch(
                "metrics.time", SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0])
            ):
                for tick in range(0, 360, 30):
                    now[0] = float(tick)
                    for i, m in enumerate(replicas):
                        if i not in (2, 6) and tick > 0:
                            continue
                        if available:
                            m.fleet.result = {**merged, "as_of_unix": tick}
                        if tick == 0 and i not in (2, 6):
                            await m.publish(0, drain_copy=True)
                            await m.publish(0, final=True)
                        else:
                            await m.publish(0)
            self.assertLessEqual(sum(size for _, _, size in records) + 16 * 464, 150000)
            self.assertLess(len(records) + 16, 1000)
            if available:
                self.assertGreaterEqual(
                    sum(t >= 180 and ("fleet" in r or "zlib64" in r) for t, r, _ in records), 2
                )

    async def test_store_off_terminal_evidence_survives_phase_five_prefix(self):
        m = Metrics(stream=io.StringIO())
        m.identity["group_id"] = "G3"
        m.fleet = Fleet("", "test-task", "G3")
        m.slots.shift = 0
        m.slots.add(1, "arrivals")
        for i in range(74):
            m.slots.finish(i * 30, 80, 200, None)
            m.slots.finish(i * 30 + 1, 2, 503, "evicted")
        m.statuses.update({"200": 74, "503": 74})
        m.stage_observe("pose", 32)
        m.shadow.update(compared=12, above_either=2, skipped_large=5)
        rng = random.Random(17)
        # Incompressible optional diagnostics exercise mandatory-record compaction.
        m.resource["noise"] = rng.randbytes(12000).hex()
        packets = []

        async def capture(event, line, check):
            packets.append(line)

        m.write_line = capture
        for final in (False, True):
            packets.clear()
            await m.publish(0, final=final, drain_copy=not final)
            size = sum(len(line.encode()) + 65 for line in packets)
            self.assertLessEqual(size, 3400)
            encoded = [json.loads(line) for line in packets]
            if "zlib64" in encoded[0]:
                report = json.loads(
                    zlib.decompress(base64.b64decode("".join(x["zlib64"] for x in encoded)))
                )
            else:
                report = encoded[0]
            self.assertEqual(report["task"], "test-task")
            self.assertEqual(report["latency200"]["n"], 74)
            self.assertEqual(report["latency200"]["phases"][0]["n"], 4)
            self.assertEqual(report["phase_status"][0], [4, 0, 4, 0])
            self.assertEqual(sum(report["http200_bins"].values()), 74)
            self.assertEqual(report["stages"]["pose"]["n"], 1)
            self.assertEqual(report["shadow"]["above_either"], 2)
            self.assertIn("throughput_200_rps", report)
            self.assertEqual(report["final"], final)
            # The prefix is older than the retiring task's report. Account for
            # every later byte allowed in the entire quiet interval.
            wire = ("\n".join(packets) + "\n").encode()
            tail = (b"P" * 200000 + wire + b"Q" * (150000 - size))[-200000:]
            self.assertIn(wire, tail)
        m.close()

    async def test_reporter_setting_controls_output_and_safe_local_fallback(self):
        for value, group, emits_fleet, emits_local in (
            ("G3,G4", "G3", True, False),
            ("G3,G4", "G2", False, True),
            ("", "G1", False, True),
            ("bogus", "G4", False, True),
        ):
            with (
                self.subTest(value=value, group=group),
                patch.dict("os.environ", {"FLEET_REPORTER_GROUPS": value}),
            ):
                m = Metrics(stream=io.StringIO())
                m.identity["group_id"] = group
                m.fleet.result = merge([], 1)
                m.fleet.status = "ok"
                output = []

                async def record(fields, cap, lane):
                    output.append(fields)

                async def silence(*args):
                    pass

                m.bounded_snapshot = record
                m.write_line = silence
                start = json.loads(m.format_event("starting", {}))
                self.assertEqual("fleet_warning" in start, not m.fleet.reporters)
                await m.publish(0)
                self.assertEqual(any("fleet" in row for row in output), emits_fleet)
                self.assertEqual(any("latency200" in row for row in output), emits_local)
                m.close()

    async def test_drain_plus_final_when_store_unavailable(self):
        m = Metrics(stream=io.StringIO())
        m.identity["group_id"] = "G1"
        m.fleet = Fleet("", "task0", "G1")
        await m.publish(0, drain_copy=True)
        await m.publish(0, final=True)
        rows = [json.loads(s) for s in m.stream.getvalue().splitlines()]
        rows = [
            json.loads(zlib.decompress(base64.b64decode(row["zlib64"]))) if "zlib64" in row else row
            for row in rows
        ]
        self.assertTrue(rows[0]["drain_copy"])
        self.assertTrue(rows[-1]["final"])
        self.assertLessEqual(len(m.stream.getvalue().encode()), 6800)
