import asyncio
from time import monotonic

from admission import Busy, Receivers
from aiohttp import web
from batching import Batcher
from config import Config
from metrics import Metrics
from pose_decode import InvalidPrediction, ModelError
from preprocess import Oversize

RECEIVE_STARTED = web.RequestKey("receive_started", float)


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
            self.metrics.error("model", type(prediction).__name__)
            return web.Response(status=500, headers={"X-Rejection-Reason": "internal_model_error"})
        if prediction is None:
            return web.Response(status=400)
        return web.json_response({"request_id": rid, **prediction})

    async def infer(self, request: web.Request) -> web.Response:
        start = request.get(RECEIVE_STARTED, monotonic())
        span = {"start": start}
        rid = request.headers.get("X-Request-Id")
        self.metrics.received += 1
        if not rid:
            self.metrics.http_errors["missing_request_id"] += 1
            self.metrics.finished("", 400, span)
            return web.Response(status=400)
        try:
            response = await self.respond(request, rid, span)
        except Busy as exc:
            reason = exc.reason
            if reason == "deadline":
                self.metrics.timeouts["queue"] += 1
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
            self.metrics.finished(rid, response.status, span)
            return response
        self.metrics.rejected[reason] += 1
        self.metrics.finished(rid, 503, span)
        return web.Response(status=503, headers={"X-Rejection-Reason": reason})
