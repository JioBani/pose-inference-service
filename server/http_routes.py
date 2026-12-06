import asyncio
import json
from time import monotonic

from admission import Busy, Receivers
from aiohttp import web
from batching import Batcher
from config import Config
from engine import DetectorPrediction
from metrics import Metrics
from pose_decode import InvalidPrediction, ModelError
from preprocess import Oversize

RECEIVE_STARTED = web.RequestKey("receive_started", float)


class PredictionResponse(web.Response):
    def __init__(self, rid: str, prediction: dict, deadline: float, span: dict, metrics: Metrics):
        super().__init__(
            text=json.dumps({"request_id": rid, **prediction}), content_type="application/json"
        )
        self.rid = rid
        self.deadline = deadline
        self.span = span
        self.metrics = metrics
        if isinstance(prediction, DetectorPrediction):
            self.headers["X-Detector-Precision"] = prediction.precision
            self.headers["X-Inference-Batch"] = str(prediction.batch_id)

    async def prepare(self, request):
        if not self.prepared:
            # Serialization and response middleware may have consumed the remaining budget.
            if monotonic() >= self.deadline:
                self.set_status(503)
                self.body = b""
                for header in ("Content-Type", "X-Detector-Precision", "X-Inference-Batch"):
                    self.headers.pop(header, None)
                self.headers["X-Rejection-Reason"] = "deadline"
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
        return web.Response(
            status=200 if self.batcher.ready else 503, headers={"X-Backend": self.config.backend}
        )

    def new_body(self, request: web.Request) -> bytearray:
        return bytearray()

    async def read_body(self, request: web.Request) -> bytearray:
        body = self.new_body(request)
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
        if not self.batcher.ready:
            raise Busy("not_ready")
        deadline = span["start"] + self.config.request_deadline
        with self.receivers.slot():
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
        return PredictionResponse(rid, prediction, deadline, span, self.metrics)

    async def infer(self, request: web.Request) -> web.Response:
        start = request.get(RECEIVE_STARTED, monotonic())
        span = {"start": start}
        rid = request.headers.get("X-Request-Id")
        self.metrics.received += 1
        if self.metrics.control is not None:
            self.metrics.control.observe()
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
        self.metrics.rejected[reason] += 1
        self.metrics.finished(rid, 503, span)
        return web.Response(status=503, headers={"X-Rejection-Reason": reason})
