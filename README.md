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

The service accepts JPEGs up to 64 MiB and 108 megapixels. At default concurrency, 16 uploads, four queued bodies and four in-flight bodies can hold 1.5 GiB of encoded content. Each task accepts a batch of up to four images and holds up to four requests in its waiting queue. LIFO requires the queue limit to be at least the batch size.

On CUDA OOM the worker clears the allocator cache and halves the failed group, down to individual images. Before each retry it checks each request's remaining time against the recent batch estimate and the elapsed inference attempts. Rows with insufficient time receive 503 with reason `deadline`. Successful subgroups return their predictions as soon as they finish. A single-image OOM returns 503 with reason `backend_error`. An internal model error affects only the subgroup that raised it.

A batch with any successful prediction resets the device/model failure streak. Otherwise, a confirmed device or internal model error counts once toward `MODEL_ERROR_LIMIT`, regardless of image size. The size exception applies only to an image that still runs out of memory when inferred alone and has at least 24 million pixels (6000 x 4000). Such a row, an input error or an expired request leaves the streak unchanged when there is no countable failure in the batch. Logs share a two-line rolling one-second limit across startup, summaries and shutdown.

The `X-Backend` header on `/health` and the `backend` field on periodic summaries identify the active engine.

## Deployment settings

The internal ALB distributes requests by round robin. Two core hosts and six extra hosts each run one GPU task. Each group has a desired count of two throughout the run. All use LIFO admission, zero batch wait, and sequential inference. All groups use a maximum batch size of four and a queue limit of four, fixed at startup. A task processes the available requests immediately, including batches smaller than four. Baseline inference uses FP32 with TF32 disabled. Under overload the worker switches both detector and pose inference to FP16 and allows TF32 for eligible FP32 operations. The fixed-capacity controller uses C = 8 requests/s per task. Entry requires at least 8.8 arrivals/s averaged over five seconds and at least 150 ms at queue capacity in each second. After at least 15 seconds in overload mode, exit requires a five-second average below 7.6 arrivals/s and at least 750 ms with an empty queue in each second. The configured projection ratio of 2.8 is unused by this fixed-capacity decision. Batch and queue limits stay fixed across precision switches.

All groups disable shadow inference with `SHADOW_RATE=0`. Each task records cumulative telemetry. G3 and G4 report fleet summaries when shared snapshots are available.

The two pools keep their desired capacity at two and six hosts throughout the run, including idle periods. Three CloudWatch alarms monitor target health and load balancer errors. ECS replaces failed tasks and the Auto Scaling groups replace failed hosts. The image mapping pins the deployment image by manifest digest. See the [deployment template](exam/template.yaml) and [image mapping](exam/images.json).

### Round-3 overload experiment

With `CUDA_GRAPHS=1` the real backend captures each detector (640×640) and pose
(384×288) backbone and head after the normal eager startup warm-up. The default
is `0`. Other values exit with status 2. The preprocessor, detection NMS, pose
decoder and reference shadow continue to run eagerly. Each capture uses fixed
input and output buffers in its own private pool. Replay copies the request
into the input and clones the raw outputs before postprocessing.

With switching enabled, the device worker prepares separate graphs for the
configured overload precision and the baseline FP32 precision. For B4/Q4 it
attempts overload B4 first. Each mode covers B1 through B4. B8 configurations attempt B8 first in each mode. The worker checks shape, strides, device,
dtype, autocast configuration and both TF32 flags before dispatch. An eager
FP32 guard retry can therefore run alongside captured overload requests.
If a shadow changes a stage's channels-last weight storage, that stage stays eager.

The `ready.cuda_graphs` report lists each mode's detector AMP, pose AMP, cuDNN
TF32 and matmul TF32 flags in that order (`amp_tf32`). The `det` and `pose`
rows hold batch size, status, setup milliseconds and process VRAM reserved
after that attempt in MiB. `ok` marks a replay-tested graph. Failed captures,
insufficient eager memory headroom and skipped attempts use the eager path for
that combination. The startup watchdog still covers load, warm-up and capture.
The worker reserves three seconds for readiness and checks remaining time
between warm-ups and capture attempts. A CUDA call already running can
outlast that reserve. When the ready line would exceed 1,024 bytes, its
`cuda_graphs.zlib64` holds the same JSON report compressed with zlib and base64.

Enable with `OVERLOAD_SWITCH=1` on B1/Q2, B4/Q4 or B8/Q8 with LIFO/W0. A low-load batch uses detector and pose FP32 with both TF32 flags off. The single model worker applies these settings to overloaded batches:

| Variable | Default | Values |
|---|---|---|
| `OVERLOAD_DET_PRECISION` | `fp32` | `fp32`, `fp16` |
| `OVERLOAD_POSE_PRECISION` | `fp16` | `fp32`, `fp16` |
| `OVERLOAD_TF32` | `0` | `0` or `1` for both cuDNN and matmul |
| `OVERLOAD_RATE_GATE` | `0` | `0` for online estimation, `1` for fixed-capacity rate gates |
| `OVERLOAD_CAPACITY_RPS` | `0` | Optional measured FP32 B1 capacity in images/s |
| `OVERLOAD_ENTRY_QFULL_MS` | 250 for B1, 150 for B4, 75 for B8 | Minimum time at the full queue depth in each complete one-second bucket, in (0, 1000] ms |
| `OVERLOAD_FP32_RATIO` | B8 pose-only 1.09, B8 detector + pose FP16 1.75, otherwise 1.15 | Positive FP32/overload service-time ratio for a full-batch fallback projection (local pose-only B4: 327/285) |
| `OVERLOAD_DET_GUARD_DELTA` | unset | Calibrated sigmoid score gap in [0, 1] |
| `OVERLOAD_TRIAL_START_MONOTONIC_S` | process measurement start | Optional shared clock origin for an isolated trial |

Entry requires five consecutive completed one-second buckets each with at least the configured time at the queue limit (75 ms for B8, 150 ms for B4, 250 ms for B1), and at least five seconds in FP32. In the default mode the server measures successful main-path FP32 B1 service time from the start of batch processing through model return, excluding the prior shadow wait. The EMA starts at the first sample, uses alpha=1/8, and becomes eligible at sample 32 for B1. For B4 and B8, use eight successful whole batches. At B4, at 327 ms each, eight require about 2.6 seconds, while 32 require about 10.5 seconds, longer than the minimum five-second entry window. Each batch-size EMA uses its own successful un-retried batch duration divided by its actual size. The B4 entry threshold is the midpoint of the 100 to 200 ms grid range that passed all seven virtual profiles with both zero and 30 ms fixed partial-batch cost. Before the full-size EMA is ready the server uses the configured capacity if positive. B4 and B8 can also use their full-size overloaded per-image EMA times `OVERLOAD_FP32_RATIO`. Without either estimate, 15 consecutive complete post-entry buckets each at least 750 ms empty permit an FP32 probe at the next batch. For each full second it computes projected FP32 utilization as the five-second mean arrival rate times the estimated seconds per image. Exit requires 15 complete post-entry buckets all below 0.95 utilization and at least 750 ms at depth zero in each of the last five buckets. The fixed-capacity option adds a 1.10C entry threshold and uses a five-second mean below 0.95C for exit, with 15 seconds minimum residence. A missing capacity in this optional mode holds baseline.

With the guard enabled on overloaded FP16 detection, the original class-wise NMS head returns distinct person detections. The server compares the highest and second-highest class-0 sigmoid scores at or above 0.3. A gap strictly below the configured delta causes one detector-only rerun of the affected rows in their original order with FP32 and both TF32 flags off. Zero or one eligible person keeps the initial detection. Using the complete NMS head costs time even if a rerun is unnecessary; the delta must be calibrated on the same candidate set.

For trials use the default `GROUP_ID` and a monotonic origin shared with the sender. A task's `overload` aggregate contains `trial_start`, up to 90 completed `queue_second` records (19 outside trial mode), and up to 256 `precision_switch` records. Deduplicate by process, event and `monotonic_s`. Each bucket reports `fp32_samples`, `t32_ema_s`, `mean_arrival_rps_5s`, `u32_source` and `u32`. Mode names are `fp32` and `overload`; precision fields report the actual stage settings. The fleet preserves per-task transitions and dwell.

Budgeted task and fleet snapshots carry the same `precision_v1[group]` block. For each task, `mode` and `transition_count` are cumulative. The first `switch_ms` value is a monotonic timestamp in milliseconds and subsequent values are elapsed milliseconds. Modes alternate from `first_mode`. The difference between `transition_count` and the array length gives the number of older transitions omitted. The group's `guard` reports eligible guarded detector images, FP32 rerun images and their ratio `f` (null for zero eligible images). Its optional packed UTC slot columns contain the two counts for recomputing the ratio. An OOM retry that repeats the guarded detection counts as additional detector work.
