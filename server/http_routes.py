import asyncio
import json
from time import monotonic

from admission import Busy, Receivers
from aiohttp import web
from batching import Batcher
from config import Config
from metrics import Metrics
from pose_decode import InvalidPrediction, ModelError
from preprocess import Oversize


class PredictionResponse(web.Response):
    def __init__(self, rid: str, prediction: dict, deadline: float, span: dict, metrics: Metrics):
        started = monotonic()
        super().__init__(
            text=json.dumps({"request_id": rid, **prediction}), content_type="application/json"
        )
        metrics.stage_observe("serialization", (monotonic() - started) * 1000)
        self.rid = rid
        self.deadline = deadline
        self.span = span
        self.metrics = metrics
        self.after_send = None

    async def write_eof(self, data=b""):
        await super().write_eof(data)
        callback, self.after_send = self.after_send, None
        if callback and self.status == 200:
            callback()

    async def prepare(self, request):
        if not self.prepared:
            # Serialization and response middleware may have consumed the remaining budget.
            if monotonic() >= self.deadline:
                self.set_status(503)
                self.body = b""
                self.headers.pop("Content-Type", None)
                self.headers["X-Rejection-Reason"] = "deadline"
                self.span["reason"] = "deadline.response_prepare"
                self.headers["X-Rejection-Detail"] = self.span["reason"]
                self.metrics.rejected["deadline"] += 1
                self.metrics.timeouts["response_prepare"] += 1
            self.metrics.finished(self.rid, self.status, self.span)
        return await super().prepare(request)


class Routes:
    def __init__(self, config: Config, batcher: Batcher, metrics: Metrics):
        self.config = config
        self.batcher = batcher
        self.metrics = metrics
        self.receivers = Receivers(config.receiving)

    async def health(self, request: web.Request) -> web.Response:
        headers = {"X-Backend": self.config.backend}
        if not self.batcher.ready:
            headers["X-Rejection-Detail"] = "not_ready"
        return web.Response(status=200 if self.batcher.ready else 503, headers=headers)

    async def read_body(self, request: web.Request) -> bytearray:
        body = bytearray()
        async for chunk in request.content.iter_chunked(65536):
            if len(body) + len(chunk) > self.config.body_bytes:
                raise OverflowError("body_limit")
            body.extend(chunk)
        return body

    async def respond(self, request: web.Request, rid: str, span: dict) -> web.Response:
        if request.content_length is not None and request.content_length > self.config.body_bytes:
            return web.Response(status=413)
        if request.headers.get("Content-Encoding", "identity").lower() != "identity":
            return web.Response(status=415)
        if not self.batcher.accepting:
            raise Busy("not_ready")
        deadline = span["start"] + self.config.request_deadline
        with self.receivers.slot():
            started = monotonic()
            try:
                body = await asyncio.wait_for(
                    self.read_body(request),
                    min(self.config.receive_timeout, deadline - monotonic()),
                )
            except OverflowError:
                return web.Response(status=413)
            except asyncio.TimeoutError:
                self.metrics.timeouts["receive"] += 1
                return web.Response(status=408)
            finally:
                self.metrics.stage_observe("upload", (monotonic() - started) * 1000)
        span["receive"] = (monotonic() - span["start"]) * 1000
        prediction = await self.batcher.submit(body, span, deadline)
        if isinstance(prediction, Oversize):
            return web.Response(status=413)
        if isinstance(prediction, InvalidPrediction):
            self.metrics.error("input", type(prediction).__name__)
            return web.Response(status=422, headers={"X-Rejection-Reason": "invalid_prediction"})
        if isinstance(prediction, ModelError):
            return web.Response(status=500, headers={"X-Rejection-Reason": "internal_model_error"})
        if prediction is None:
            return web.Response(status=400)
        response = PredictionResponse(rid, prediction, deadline, span, self.metrics)
        shadow = self.batcher.shadow
        if shadow and shadow.sample():
            response.after_send = lambda: shadow.offer(self.batcher, body, prediction)
        return response

    async def infer(self, request: web.Request) -> web.Response:
        start = monotonic()
        self.batcher.last_infer = start
        self.batcher.http_inflight += 1
        try:
            return await self.handle_infer(request, start)
        finally:
            self.batcher.http_inflight -= 1

    async def handle_infer(self, request: web.Request, start: float) -> web.Response:
        span = {"start": start}
        rid = request.headers.get("X-Request-Id")
        if self.metrics.overload is not None:
            self.metrics.overload.count("arrivals", start)
        self.metrics.aggregate.arrival(start)
        self.metrics.slots.add(start, "arrivals")
        if not rid:
            self.metrics.http_errors["missing_request_id"] += 1
            self.metrics.finished("", 400, span)
            return web.Response(status=400)
        try:
            response = await self.respond(request, rid, span)
        except asyncio.CancelledError:
            self.metrics.cancelled += 1
            raise
        except Busy as exc:
            reason = exc.reason
            span["reason"] = "deadline." + exc.stage if reason == "deadline" else reason
            if reason == "deadline":
                self.metrics.timeouts[exc.stage] += 1
        else:
            reasons = {
                400: "invalid_jpeg",
                408: "receive_timeout",
                413: "body_or_pixel_limit",
                415: "content_encoding",
                422: "invalid_prediction",
                500: "internal_model_error",
            }
            if response.status in reasons:
                self.metrics.http_errors[reasons[response.status]] += 1
            if not isinstance(response, PredictionResponse):
                self.metrics.finished(rid, response.status, span)
            return response
        if self.batcher.shadow:
            self.batcher.shadow.last_busy = monotonic()
        self.metrics.rejected[reason] += 1
        self.metrics.finished(rid, 503, span)
        return web.Response(
            status=503, headers={"X-Rejection-Reason": reason, "X-Rejection-Detail": span["reason"]}
        )
