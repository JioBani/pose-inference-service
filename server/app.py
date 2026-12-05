import asyncio
import json
import logging
import os
import socket
import threading
import time
from collections import Counter
from contextlib import suppress

import numpy as np
from aiohttp import web

from backend import FakeBackend, RealBackend, Oversize
from scheduler import Busy, Scheduler


def setting(name, default, minimum):
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(name)
    return value


def application():
    policy = os.getenv("QUEUE_POLICY", "fifo")
    if policy not in {"fifo", "lifo"}:
        raise ValueError("QUEUE_POLICY")
    mode = os.getenv("BACKEND", "fake")
    threads = setting("CPU_THREADS", 4, 1)
    if mode == "real":
        backend = RealBackend(threads, os.getenv("PRECISION", "fp32"),
                              setting("MODEL_ERROR_LIMIT", 3, 1),
                              setting("MODEL_TIMEOUT_MS", 10000, 1) / 1000)
    elif mode == "fake":
        backend = FakeBackend(threads, setting("STARTUP_MS", 0, 0) / 1000,
                              setting("FAKE_BATCH_MS", 10, 0) / 1000)
    else:
        raise ValueError("BACKEND")
    scheduler = Scheduler(backend, setting("BATCH_SIZE", 4, 1),
                          setting("BATCH_WAIT_MS", 4, 0) / 1000,
                          setting("QUEUE_LIMIT", 64, 1),
                          setting("QUEUE_TIMEOUT_MS", 500, 1) / 1000, policy)
    counts = Counter()
    target = socket.gethostname()
    latencies = []
    max_bytes = setting("MAX_BODY_BYTES", 16 * 1024**2, 1)
    setting("MAX_IMAGE_PIXELS", 16000000, 1)
    receive_limit = setting("MAX_RECEIVING", 16, 1)
    receiving = 0

    async def health(request):
        return web.Response(status=200 if scheduler.ready else 503)

    async def infer(request):
        nonlocal receiving
        clock = asyncio.get_running_loop().time
        arrival = clock()
        counts["received"] += 1
        rid = request.headers.get("X-Request-Id")
        if not rid:
            return web.Response(status=400)
        try:
            if request.content_length is not None and request.content_length > max_bytes:
                return web.Response(status=413)
            if request.headers.get("Content-Encoding", "identity").lower() != "identity":
                return web.Response(status=415)
            if not scheduler.ready:
                raise Busy("not_ready")
            if receiving >= receive_limit:
                raise Busy("receiving_full")
            receiving += 1
            try:
                body = bytearray()
                async for chunk in request.content.iter_chunked(65536):
                    if len(body) + len(chunk) > max_bytes:
                        return web.Response(status=413)
                    body.extend(chunk)
            finally:
                receiving -= 1
            result = await scheduler.submit(body, arrival)
        except Busy as exc:
            counts["503"] += 1
            counts[exc.reason] += 1
            return web.Response(status=503, headers={"X-Rejection-Reason": exc.reason})
        if isinstance(result, Oversize):
            return web.Response(status=413)
        if result is None:
            return web.Response(status=400)
        response = web.json_response({"request_id": rid, **result})
        counts["success"] += 1
        latencies.append(1000 * (clock() - arrival))
        return response

    async def report():
        while True:
            await asyncio.sleep(30)
            pct = np.percentile(latencies, [50, 95]).round(2).tolist() if latencies else [None, None]
            sizes = scheduler.batch_sizes
            print(json.dumps(dict(target=target, end_unix=time.time(), received=counts["received"], success=counts["success"],
                                  rejected=counts["503"], rejected_by_reason={
                                      reason: counts[reason] for reason in ("not_ready", "receiving_full",
                                      "queue_full", "evicted", "deadline", "backend_error", "shutdown")},
                                  queue=len(scheduler.pending),
                                  batch_mean=sum(sizes)/len(sizes) if sizes else None,
                                  backend_errors=scheduler.errors, last_backend_error=scheduler.last_error_type,
                                  p50_ms=pct[0], p95_ms=pct[1])), flush=True)
            sizes.clear()
            scheduler.errors = 0
            scheduler.last_error_type = None
            counts.clear()
            latencies.clear()

    async def lifespan(app):
        # Return 503 during the grace period, even when the model thread is stuck.
        async def supervise():
            try:
                await scheduler.run()
            except Exception:
                logging.exception("Inference worker failed; exiting")
                # A hanging native call can block executor shutdown if SIGTERM
                # arrives during this interval. The exit timer is independent.
                threading.Timer(1, os._exit, args=(1,)).start()

        tasks = [asyncio.create_task(supervise()), asyncio.create_task(report())]
        yield
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task
        backend.close()

    app = web.Application(client_max_size=max_bytes, handler_args={"auto_decompress": False})
    app.router.add_get("/health", health)
    app.router.add_post("/infer", infer)
    app.cleanup_ctx.append(lifespan)
    return app


if __name__ == "__main__":
    web.run_app(application(), host=os.getenv("HOST", "0.0.0.0"),
                port=setting("PORT", 8080, 1), access_log=None, print=None,
                handler_cancellation=True)
