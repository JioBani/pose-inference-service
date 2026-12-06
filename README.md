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

The HTTP handler reserves a receive slot while reading a JPEG. Once the body arrives, the queue starts its own deadline. One model worker takes up to the configured batch size, selects one person per image and returns both sets of keypoints to the originating request. Engine implementations expose preparation, batch prediction and shutdown. The handler echoes the request ID. In verbose mode the summary also includes up to 96 characters of each of the three slowest requests’ IDs.

## Running and testing

```sh
BUILDX_GIT_INFO=false docker buildx build --platform linux/amd64 --provenance=false --sbom=false --load -t pose-service -f server/Dockerfile.gpu server
docker run --rm --gpus all --read-only --user 10001:10001 --tmpfs /tmp --cap-drop ALL -p 127.0.0.1:8080:8080 pose-service
docker run --rm --network none --read-only --tmpfs /tmp --user 10001:10001 --cap-drop ALL -v "$PWD/tests:/verify/tests:ro" -e PYTHONPATH=/app:/opt/mmpose/projects/rtmpose3d pose-service python -B -m unittest discover -s /verify/tests
ruff check . && ruff format --check .
```

The CPU suite sends JPEGs over HTTP and checks IDs, coordinates, admission limits, deadlines and model failures with a deterministic model.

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
| `BACKEND`, `PRECISION` | `real`, `fp32` | The GPU backend supports `fp32`, `det_fp16` and `fp16`. Selecting `BACKEND=fake` explicitly produces synthetic responses and a startup warning. |
| `ENGINE` | Unset | Select `real` explicitly or inherit `BACKEND`. The optional test image adds the `mock` engine. Selecting `mock` in the production image exits with configuration error 2. |
| `MOCK_TIMING_PROFILE`, `MOCK_SCENARIO` | `/mock/timing-profile.json`, `representative` | In mock mode, mount a version 1 timing profile read-only. Select `local`, `pessimistic`, `representative` or `optimistic`. Batch sizes 1–4 and precisions FP32/FP16 are supported. |
| `MOCK_STARTUP_MS`, `MOCK_SLOWDOWN_FILE`, `MOCK_WRONG_PROB` | 0, unset, profile value | Simulated warm-up delay, optional file containing a positive duration multiplier reread each batch, and residual error probability for images outside the profile’s explicit error list. |
| `CUDNN_BENCHMARK`, `CHANNELS_LAST` | `0`, `off` | Set the first to `1` for cuDNN convolution autotuning. Set the second to `det`, `pose` or `both` for channels-last model weights and inputs. Either option can change keypoint values. |
| `BATCH_SIZE`, `BATCH_WAIT_MS` | 4, 0 ms | Maximum batch size and batching delay |
| `QUEUE_POLICY`, `QUEUE_LIMIT`, `QUEUE_TIMEOUT_MS` | `lifo`, 4, 500 ms | Queue order (`fifo` or `lifo`), maximum pending jobs and queue deadline |
| `MAX_BODY_BYTES`, `MAX_IMAGE_PIXELS`, `MAX_RECEIVING` | 67,108,864 bytes, 108,000,000 pixels, 16 requests | Encoded size, decoded image area and simultaneous body reads |
| `MODEL_TIMEOUT_MS`, `MODEL_ERROR_LIMIT` | 10,000 ms, 3 | After warm-up, a timed-out batch or consecutive CUDA or internal model failures makes the service unhealthy and triggers a nonzero exit. |
| `GPU_MEM_LIMIT_MB` | Unset | Optional PyTorch allocator cap in MiB, further limited to 70% of free GPU memory at model initialization when set |
| `REQUEST_DEADLINE_MS`, `RECEIVE_TIMEOUT_MS` | 10,000 ms, 10,000 ms | Budget from receipt of the request headers and maximum body upload time. |
| `STARTUP_TIMEOUT_MS` | 110,000 ms | Maximum time for model load and warm-up before a nonzero exit. The deployed service grants a 120-second health grace period. |
| `LOG_PROFILE` | `verbose` | Structured summary every 10 seconds with the three slowest requests. `normal` emits a summary every 30 seconds. Stage times are batch wall times on the host. GPU statistics are sampled when NVML is available. |
| `PIPELINE_PREFETCH` | 0 | Prepare accepted JPEGs for the next batch on CPU while the GPU processes the current batch. Batch output order and request IDs are preserved. |
| `DET_FASTPATH`, `POSE_DECODE_FAST` | 1, 1 (reference FP32) | Optional FP32 person selection and batched pose decoding. Validate coordinates before enabling either. |

Both budgets match the ten-second client limit so a slow upload can still succeed. Queue residence is separately limited to 500 ms after admission. An idle worker accepts requests with time remaining. While the worker is busy, admission compares the remaining budget with p95 of up to 32 successful batches from the last 60 seconds, capped at the model watchdog. When forming a batch, the worker checks queued requests again using the time left after waiting. A request admitted to an idle worker bypasses the estimate only in the first batch selected after admission. If a newer request overtakes it under LIFO, its next batch rechecks the remaining budget. The probe allowed after three consecutive predictive rejections also bypasses the estimate. Both still require a positive remaining budget. A dispatched batch runs to completion under the model watchdog.

The service accepts JPEGs up to 64 MiB and 108 megapixels. At default concurrency, 16 uploads, four queued bodies and four in-flight bodies can hold 1.5 GiB of encoded content. Decode runs on at most four images simultaneously. LIFO requires the queue limit to be at least the batch size.

The mock engine checks JPEGs, consumes the sampled CPU time on one worker thread and sleeps for simulated GPU work. It returns 133 pairs and triples of zeros for a successful synthetic prediction. An injected prediction error sets each x coordinate to 100. An optional `X-Mock-Image-Key` request header selects a profile key. Its default is the SHA-256 hex digest of the JPEG, so repeated images receive consistent predictions across replicas. The `loop_lag_ms.p99` log field is the 99th percentile of event-loop delay samples in that summary window.

The `X-Backend` header on `/health` and the `backend` field on periodic summaries identify the active engine.

## Deployment settings

The internal ALB uses `round_robin` across eight ECS tasks. At stack creation the Auto Scaling group requests eight g6.xlarge hosts (minimum, desired and maximum are all eight). The EC2 service requests eight tasks, each reserving one GPU. Check that all eight targets are healthy before starting load. ECS replaces a stopped task on an eligible host with a free GPU. Auto Scaling replaces a failed EC2 host and its replacement registers with ECS. During a rolling update ECS can stop one of eight healthy tasks first (minimum healthy percentage 87).

The template defaults to `BatchProfile=b4q4` (maximum batch size 4 and queue limit 4), `QueuePolicy=lifo` and `BatchWaitMs=0`. Measure correct responses per second on one L4 for each profile. Consider `b2q2` only if B4 throughput is at most 1.05 times B2 throughput and seven times B4 throughput is below 165 correct responses/s. Both profiles use LIFO and zero batch wait by default.

The task explicitly sets `BACKEND=real`, `MAX_IMAGE_PIXELS=108000000`, `MAX_BODY_BYTES=67108864` (64 MiB), and `MAX_RECEIVING=16`. For a rebuilt image, compare the public manifest digest with the build manifest digest and its config descriptor digest with the build config digest. Record the verified manifest digest in `exam/images.json`.

The template sets `DET_FASTPATH=1`, `POSE_DECODE_FAST=1` and `PIPELINE_PREFETCH=0`. Disabling prefetch avoids decoding requests later evicted by LIFO. At 750 requests/s, one RTX 2060 retained 97.71% of its correct-response throughput at 208 requests/s. The `LogProfile` parameter sets `LOG_PROFILE` and defaults to `verbose` (10-second summaries). Select `normal` for 30-second summaries. [Deployment template](exam/template.yaml) · [Image mapping](exam/images.json)
