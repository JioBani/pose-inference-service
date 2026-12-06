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

The CPU suite sends JPEGs over HTTP and checks IDs, coordinates, admission limits, deadlines and model failures with a deterministic model. For standalone CPU HTTP tests, build `server/Dockerfile` and run with `BACKEND=fake`.

## HTTP API

`GET /health` returns 503 during model loading and warm-up, then 200 when the service can accept inference requests.

`POST /infer` accepts raw JPEG bytes and requires an `X-Request-Id` header.

Successful real-model responses report the detector precision used for that row in `X-Detector-Precision` (`fp16` or `fp32`). The process-local `X-Inference-Batch` matches `batch_id` in precision transition logs. A successful FP32 retry reports `fp32`.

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
| `ENGINE` | Unset | Leave unset to use `BACKEND`. An explicit `ENGINE=real` takes precedence. `ENGINE=mock` requires a separate test extension and exits with configuration error 2 in this image. |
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
| `OVERLOAD_DET_FP16` | 0 | If selected for deployment, the template enables this with `1`. Otherwise the code remains present and disabled. Requires `PRECISION=fp32`. |
| `FORCE_DET_PRECISION` | Unset | Testing only. Force `fp32` or `fp16` for the detector backbone and neck on HTTP inference batches. The pose model stays FP32. |
| `DET_FP16_WINDOW_S` | 5 seconds | Window for mean ingress and sustained LIFO eviction. |
| `DET_FP16_ENTER_RATIO`, `DET_FP16_EXIT_RATIO` | 1.10, 0.95 | Multipliers of the measured FP32 processing rate for entry and recovery. |
| `DET_FP16_MIN_FP32_S`, `DET_FP16_MIN_FP16_S` | 5, 15 seconds | Minimum time in each mode before automatic switching. |

The lightweight CPU environment skips the two detector model tests if their dependencies are absent. Run the full suite in the production image with zero skips.

Automatic mode samples completed one-second intervals. It enters FP16 when every interval in the ingress window contains a LIFO eviction and the mean ingress rate reaches the entry threshold. It returns to FP32 when mean ingress falls below the exit threshold, subject to minimum residence time. The capacity estimate uses 32 successful four-image FP32 batches. It divides 128 images by the sum of model call times, excluding JPEG decoding and retries. Automatic entry waits for all 32 samples and requires LIFO.

The two modes share weights. Only the detector backbone and neck run under autocast. FP16 rounding can change the selected person box and final keypoints. The head, person selection, pose model and coordinate conversion use FP32. An FP16 exception or nonfinite result permanently disables FP16 for the lifetime of the worker, including forced mode. The affected batch retries in FP32 within the existing request and model deadlines. The service emits a rate-limited `detector_precision` event for each transition.

Both budgets match the ten-second client limit so a slow upload can still succeed. Queue residence is separately limited to 500 ms after admission. An idle worker accepts requests with time remaining. While the worker is busy, admission compares the remaining budget with p95 of up to 32 successful batches from the last 60 seconds, capped at the model watchdog. When forming a batch, the worker checks queued requests again using the time left after waiting. A request admitted to an idle worker bypasses the estimate only in the first batch selected after admission. If a newer request overtakes it under LIFO, its next batch rechecks the remaining budget. The probe allowed after three consecutive predictive rejections also bypasses the estimate. Both still require a positive remaining budget. A dispatched batch runs under its own model watchdog. The request budget is at most ten seconds. At expiry the handler returns 503 with reason `deadline`. It checks the time again after serializing a successful prediction.

The service accepts JPEGs up to 64 MiB and 108 megapixels. At default concurrency, 16 uploads, four queued bodies and four in-flight bodies can hold 1.5 GiB of encoded content. Decode runs on at most four images simultaneously. LIFO requires the queue limit to be at least the batch size.

On CUDA OOM the worker clears the allocator cache and halves the failed group, down to individual images. Before each retry it checks each request's remaining time against the recent batch estimate and the elapsed inference attempts. Rows with insufficient time receive 503 with reason `deadline`. Successful subgroups return their predictions as soon as they finish. A single-image OOM returns 503 with reason `backend_error`. An internal model error affects only the subgroup that raised it.

A batch with any successful prediction resets the device/model failure streak. Otherwise, a confirmed device or internal model error counts once toward `MODEL_ERROR_LIMIT`, regardless of image size. The size exception applies only to an image that still runs out of memory when inferred alone and has at least 24 million pixels (6000 x 4000). Such a row, an input error or an expired request leaves the streak unchanged when there is no countable failure in the batch. Logs share a two-line rolling one-second limit across startup, summaries and shutdown.

The `X-Backend` header on `/health` and the `backend` field on periodic summaries identify the active engine.

## Deployment settings

The internal ALB uses `round_robin` across eight ECS tasks. At stack creation the Auto Scaling group requests eight g6.xlarge hosts (minimum, desired and maximum are all eight). The EC2 service requests eight tasks, each reserving one GPU. Check that all eight targets are healthy before starting load. ECS replaces a stopped task on an eligible host with a free GPU. Auto Scaling replaces a failed EC2 host and its replacement registers with ECS. During a rolling update ECS can stop one of eight healthy tasks first (minimum healthy percentage 87).

The template defaults to `BatchProfile=b4q4` (maximum batch size 4 and queue limit 4), `QueuePolicy=lifo` and `BatchWaitMs=0`. Selecting `b2q2` sets both the batch and queue limit to 2.

The task sets `BACKEND=real` and `PRECISION=fp32`. The template leaves `OVERLOAD_DET_FP16` unset, so automatic switching defaults to off. Input limits are `MAX_IMAGE_PIXELS=108000000`, `MAX_BODY_BYTES=67108864` (64 MiB) and `MAX_RECEIVING=16`. The healthy-target alarm checks whether the minimum healthy target count falls below eight for two consecutive 60-second periods.

Before deployment, replace the pending entry in `exam/images.json` with the verified public image reference. Check the public manifest digest and the referenced config digest against the build record.

The template sets `DET_FASTPATH=1`, `POSE_DECODE_FAST=1` and `PIPELINE_PREFETCH=0`. Disabling prefetch avoids decoding requests later evicted by LIFO. The `LogProfile` parameter sets `LOG_PROFILE` and defaults to `verbose` (10-second summaries). Select `normal` for 30-second summaries. [Deployment template](exam/template.yaml) · [Image mapping](exam/images.json)
