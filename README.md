# Pose inference service

The service detects one person in a JPEG and estimates 133 whole-body keypoints. The GPU image built from `server/Dockerfile.gpu` includes the detector, pose model and weights. It runs on Linux amd64 with an NVIDIA GPU, listens on port 8080, and supports a read-only root filesystem with a writable `/tmp` under UID 10001.

## Server structure

```text
app.py
  +-- http_routes -> receivers -> batcher -> admission queue
  +-- batching -> engine -> preprocess / pose_core -> detector / pose_decode
  +-- lifecycle -> warm-up, readiness, drain and fail-stop
  +-- metrics -> request, batch, process and GPU summaries
```

The HTTP handler reserves a receive slot while reading a JPEG. Once the body arrives, the queue starts its own deadline. One model worker takes up to the configured batch size, selects one person per image and returns both sets of keypoints to the originating request. Engine implementations expose preparation, batch prediction and shutdown. The handler echoes the request ID. Logs omit request IDs.

## Running and testing

```sh
BUILDX_GIT_INFO=false docker buildx build --platform linux/amd64 --provenance=false --sbom=false --load -t pose-service -f server/Dockerfile.gpu server
docker run --rm --gpus all --read-only --user 10001:10001 --tmpfs /tmp --cap-drop ALL -p 127.0.0.1:8080:8080 pose-service
docker run --rm --network none --read-only --tmpfs /tmp --user 10001:10001 --cap-drop ALL -v "$PWD/tests:/verify/tests:ro" -e PYTHONPATH=/app:/opt/mmpose/projects/rtmpose3d pose-service python -B -m unittest discover -s /verify/tests
ruff check . && ruff format --check .
```

The CPU suite sends JPEGs over HTTP and checks IDs, coordinates, admission limits, deadlines and model failures with a deterministic model. Use the production image with `BACKEND=fake` for a standalone CPU HTTP test.

## HTTP API

`GET /health` returns 503 during model loading and warm-up, then 200 when the service can accept inference requests.

`POST /infer` accepts raw JPEG bytes and requires an `X-Request-Id` header.

```sh
curl --fail-with-body -H 'Content-Type: image/jpeg' -H 'X-Request-Id: frame-42' \
  --data-binary @frame.jpg http://localhost:8080/infer
```

A 200 response contains the same ID in `request_id`, 133 image-space `[x, y]` pairs in pixels in `keypoints_2d`, and 133 camera-space `[x, y, z]` triples in meters in `keypoints_3d`. A missing request ID or unreadable JPEG returns 400. An oversized input returns 413, and unsupported content encoding returns 415. A body read timeout returns 408. An unusable prediction for one image returns 422 and leaves its batch peers available. An internal model error returns 500. A 503 from this inference endpoint includes `X-Rejection-Reason`.

## Configuration

| Environment variable | GPU image default | Effect |
|---|---|---|
| `HOST`, `PORT` | `0.0.0.0`, `8080` | HTTP listen address and port |
| `BACKEND`, `PRECISION` | `real`, `fp32` | The GPU backend runs both models in FP32. Selecting `BACKEND=fake` explicitly produces synthetic responses and a startup warning. |
| `CUDNN_BENCHMARK`, `CHANNELS_LAST` | `0`, `off` | Set the first to `1` for cuDNN convolution autotuning. Set the second to `det`, `pose` or `both` for channels-last model weights and inputs. Either option can change keypoint values. |
| `BATCH_SIZE`, `BATCH_WAIT_MS` | 4, 0 ms | Maximum batch size and batching delay |
| `QUEUE_POLICY`, `QUEUE_LIMIT`, `QUEUE_TIMEOUT_MS` | `lifo`, 4, 500 ms | Queue order (`fifo` or `lifo`), maximum pending jobs and queue deadline |
| `MAX_BODY_BYTES`, `MAX_IMAGE_PIXELS`, `MAX_RECEIVING` | 67,108,864 bytes, 108,000,000 pixels, 16 requests | Encoded size, decoded image area and simultaneous body reads |
| `MODEL_TIMEOUT_MS`, `MODEL_ERROR_LIMIT` | 10,000 ms, 3 | After warm-up, a timed-out batch or consecutive CUDA or internal model failures makes the service unhealthy and triggers a nonzero exit. |
| `GPU_MEM_LIMIT_MB` | Unset | Optional PyTorch allocator cap in MiB, further limited to 70% of free GPU memory at model initialization when set |
| `REQUEST_DEADLINE_MS`, `RECEIVE_TIMEOUT_MS` | 10,000 ms, 10,000 ms | Budget from HTTP handler entry and maximum body upload time. |
| `STARTUP_TIMEOUT_MS` | 110,000 ms | Maximum time for model load and warm-up before a nonzero exit. The deployed service grants a 120-second health grace period. |
| `LOG_PROFILE` | `verbose` | Both accepted profiles emit cumulative telemetry. |
| `AGGREGATE_INTERVAL_S` | `30` | Cumulative report cadence, 30 to 120 seconds. See [slot history](server/slot_history.py) and [fleet reporting](server/fleet.py). |
| `DET_FASTPATH`, `POSE_DECODE_FAST` | 1, 1 (reference FP32) | Optional FP32 person selection and batched pose decoding. Validate coordinates before enabling either. |

The lightweight CPU environment skips the detector model test if its dependencies are absent. Run the full suite in the production image with zero skips.

Both budgets match the ten-second client limit so a slow upload can still succeed. Queue residence is separately limited to 500 ms after admission. An idle worker accepts requests with time remaining. While the worker is busy, admission compares the remaining budget with p95 of up to 32 successful batches from the last 60 seconds, capped at the model watchdog. When forming a batch, the worker checks queued requests again using the time left after waiting. A request admitted to an idle worker bypasses the estimate only in the first batch selected after admission. If a newer request overtakes it under LIFO, its next batch rechecks the remaining budget. The probe allowed after three consecutive predictive rejections also bypasses the estimate. Both still require a positive remaining budget. A dispatched batch runs under its own model watchdog. The request budget is at most ten seconds. At expiry the handler returns 503 with reason `deadline`. It checks the time again after serializing a successful prediction.

The service accepts JPEGs up to 64 MiB and 108 megapixels. At default concurrency, 16 uploads, four queued bodies and four in-flight bodies can hold 1.5 GiB of encoded content. A selected batch contains up to four images in G1, one in G2 and G3, and eight in G4. The decode thread pool limits how many images in that batch can be decoded concurrently. LIFO requires the queue limit to be at least the batch size.

On CUDA OOM the worker clears the allocator cache and halves the failed group, down to individual images. Before each retry it checks each request's remaining time against the recent batch estimate and the elapsed inference attempts. Rows with insufficient time receive 503 with reason `deadline`. Successful subgroups return their predictions as soon as they finish. A single-image OOM returns 503 with reason `backend_error`. An internal model error affects only the subgroup that raised it.

A batch with any successful prediction resets the device/model failure streak. Otherwise, a confirmed device or internal model error counts once toward `MODEL_ERROR_LIMIT`, regardless of image size. The size exception applies only to an image that still runs out of memory when inferred alone and has at least 24 million pixels (6000 x 4000). Such a row, an input error or an expired request leaves the streak unchanged when there is no countable failure in the batch. Logs share a two-line rolling one-second limit across startup, summaries and shutdown.

The `X-Backend` header on `/health` and the `backend` field on periodic summaries identify the active engine.

## Deployment settings

The internal ALB distributes requests by round robin. Two core hosts and six extra hosts each run one GPU task. Each group has a desired count of two throughout the run. All use LIFO admission, zero batch wait, and sequential inference. The table shows the deployed settings.

| Group | Detector / pose | TF32 allowed | Batch / queue |
|---|---|---|---|
| G1 | FP32 / FP32 | No | 4 / 4 |
| G2 | FP32 / FP32 | No | 1 / 2 |
| G3 | FP16 / FP32 | No | 1 / 2 |
| G4 | FP16 / FP16 | Yes | 8 / 8 |

Idle tasks can compare successful predictions with an FP32 reference, up to 30 starts per rolling minute. Recent overload suppresses shadow starts. Each task records cumulative telemetry. G3 and G4 report fleet summaries when shared snapshots are available.

The two pools keep their desired capacity at two and six hosts throughout the run, including idle periods. Three CloudWatch alarms monitor target health and load balancer errors. ECS replaces failed tasks and the Auto Scaling groups replace failed hosts. The image mapping pins the deployment image by manifest digest. See the [deployment template](exam/template.yaml) and [image mapping](exam/images.json).
