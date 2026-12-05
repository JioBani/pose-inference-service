# Pose inference service

The service detects one person in a JPEG and estimates 133 whole-body keypoints. The GPU image built from `server/Dockerfile.gpu` includes the detector, pose model and weights. It runs on Linux amd64 with an NVIDIA GPU, listens on port 8080, and supports a read-only root filesystem with a writable `/tmp` under UID 10001.

## HTTP API

`GET /health` returns 503 during model loading and warm-up, then 200 when the service can accept inference requests.

`POST /infer` accepts raw JPEG bytes and requires an `X-Request-Id` header.

```sh
curl --fail-with-body -H 'Content-Type: image/jpeg' -H 'X-Request-Id: frame-42' \
  --data-binary @frame.jpg http://localhost:8080/infer
```

A 200 response contains the same ID in `request_id`, 133 image-space `[x, y]` pairs in pixels in `keypoints_2d`, and 133 camera-space `[x, y, z]` triples in meters in `keypoints_3d`. A missing request ID or unreadable JPEG returns 400. An oversized input returns 413, and unsupported content encoding returns 415. A 503 response includes `X-Rejection-Reason`.

## Configuration

| Environment variable | GPU image default | Effect |
|---|---|---|
| `HOST`, `PORT` | `0.0.0.0`, `8080` | HTTP listen address and port |
| `BACKEND`, `PRECISION` | `real`, `fp32` | The GPU backend supports `fp32`, `det_fp16` and `fp16`. The CPU development image uses `fake` for synthetic responses. |
| `CUDNN_BENCHMARK`, `CHANNELS_LAST` | `0`, `off` | Set the first to `1` for cuDNN convolution autotuning. Set the second to `det`, `pose` or `both` for channels-last model weights and inputs. Either option can change keypoint values. |
| `BATCH_SIZE`, `BATCH_WAIT_MS` | 4, 4 ms | Maximum batch size and batching delay |
| `QUEUE_POLICY`, `QUEUE_LIMIT`, `QUEUE_TIMEOUT_MS` | `fifo`, 64, 500 ms | Queue order (`fifo` or `lifo`), maximum pending jobs and queue deadline |
| `MAX_BODY_BYTES`, `MAX_IMAGE_PIXELS`, `MAX_RECEIVING` | 16,777,216 bytes, 16,000,000 pixels, 16 requests | Encoded size, decoded image area and simultaneous body reads |
| `MODEL_TIMEOUT_MS`, `MODEL_ERROR_LIMIT` | 10,000 ms, 3 | After warm-up, a timed-out batch or consecutive model failures makes the service unhealthy and triggers a nonzero exit. |
| `GPU_MEM_LIMIT_MB` | Unset | Optional PyTorch allocator cap in MiB, further limited to 70% of free GPU memory at model initialization when set |

The CloudFormation template deploys an internal load balancer and a GPU-backed ECS service. It sets the batch size to 4, the batch wait to 12 ms, and the pending queue limit to 8. The image mapping supplies the registry address. [Deployment template](exam/template.yaml) · [Image mapping](exam/images.json)
