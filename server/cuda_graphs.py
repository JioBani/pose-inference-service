"""Optional, single-device-worker CUDA graphs for the tensor-only model forwards."""

from dataclasses import dataclass
from time import monotonic


@dataclass
class HeadOutput:
    values: object


def clone_outputs(values):
    if isinstance(values, (tuple, list)):
        return type(values)(clone_outputs(t) for t in values)
    return values.clone()


@dataclass
class CapturedForward:
    graph: object
    image: object
    outputs: object

    def accepts(self, image):
        return (
            image.shape == self.image.shape
            and image.dtype == self.image.dtype
            and image.device == self.image.device
            and image.stride() == self.image.stride()
        )

    def __call__(self, image):
        self.image.copy_(image)
        self.graph.replay()
        # Head postprocessing owns its outputs, including in-place transforms.
        return HeadOutput(clone_outputs(self.outputs))


class Stage:
    def __init__(self, core, name, torch):
        self.core, self.name, self.torch = core, name, torch
        self.model = core.detector if name == "det" else core.pose
        self.head = self.model.bbox_head if name == "det" else self.model.head
        self.extract = self.model.extract_feat
        self.forward = self.head.forward
        self.captures = {}

    def key(self, batch):
        backends = self.torch.backends
        amp = self.core.det_amp if self.name == "det" else self.core.pose_amp
        return (
            self.core.precision_mode,
            amp,
            backends.cudnn.allow_tf32,
            backends.cuda.matmul.allow_tf32,
            batch,
        )

    def install(self):
        # Both MM heads hand features directly to forward(), then run their own
        # normal predict_by_feat/decode. Other feature values always stay eager.
        def extract(image):
            if not self.core.reference_active:
                graph = self.captures.get(self.key(image.shape[0]))
                if graph is not None and graph.accepts(image):
                    return graph(image)
            return self.extract(image)

        def forward(features):
            if isinstance(features, HeadOutput):
                return features.values
            return self.forward(features)

        self.model.extract_feat = extract
        self.head.forward = forward

    def capture(self, batch, deadline):
        torch = self.torch
        cuda = torch.cuda
        height, width = (640, 640) if self.name == "det" else (384, 288)
        layout = self.core.layout in (self.name, "both")
        image = torch.empty(
            (batch, 3, height, width),
            device="cuda:0",
            dtype=torch.float32,
            memory_format=torch.channels_last if layout else torch.contiguous_format,
        ).zero_()
        stream = cuda.Stream()
        stream.wait_stream(cuda.current_stream())
        # Detector autocast is already scoped inside extract_feat. Pose autocast
        # covers its backbone and head exactly as in the eager pose test_step.
        with (
            torch.no_grad(),
            cuda.stream(stream),
            torch.autocast(
                "cuda", enabled=self.name == "pose" and self.core.pose_amp, cache_enabled=False
            ),
        ):
            for _ in range(3):
                self.forward(self.extract(image))
                stream.synchronize()
                if monotonic() >= deadline:
                    raise TimeoutError
            graph = cuda.CUDAGraph()
            # A private pool per graph permits arbitrary replay order by mode/B.
            with cuda.graph(graph, stream=stream):
                outputs = self.forward(self.extract(image))
            graph.replay()
            stream.synchronize()
        return CapturedForward(graph, image, outputs)


def capture_sizes(batch):
    if batch == 8:
        return (8, 4, 1, 2, 3)
    priority = min(batch, 4)
    return tuple(dict.fromkeys([priority, 1, 2, 3, 4]))


def prepare_graphs(core, config, deadline):
    import torch

    cuda = torch.cuda
    modes = ("overload", "fp32") if config.overload_switch else ("static",)
    report = {"cols": ["B", "status", "ms", "reserved_MiB"], "modes": {}}
    sides = [Stage(core, name, torch) for name in ("det", "pose")]
    # Preserve space for the eager working set (shadow, uncaptured shapes, NMS).
    workspace = max(0, cuda.max_memory_allocated() - cuda.memory_allocated())
    # Stop starting optional work early enough to finish the current CUDA call.
    cutoff = deadline - 3
    longest = 0
    try:
        for mode in modes:
            if config.overload_switch:
                core.set_precision(mode)
            records = report["modes"][mode] = {
                "amp_tf32": [
                    int(v)
                    for v in (
                        core.det_amp,
                        core.pose_amp,
                        torch.backends.cudnn.allow_tf32,
                        torch.backends.cuda.matmul.allow_tf32,
                    )
                ],
                "det": [],
                "pose": [],
            }
            for batch in capture_sizes(config.batch):
                for stage in sides:
                    started = monotonic()
                    capture = None
                    reserved = None
                    if started + max(1, longest * 2) >= cutoff:
                        status = "budget"
                    elif core.shadow_boxes and core.layout in (stage.name, "both"):
                        # Shadow changes parameter storage in this layout.
                        status = "layout"
                    else:
                        try:
                            allocated = cuda.memory_allocated()
                            cuda.reset_peak_memory_stats()
                            capture = stage.capture(batch, cutoff)
                            workspace = max(workspace, cuda.max_memory_allocated() - allocated)
                            free, _ = cuda.mem_get_info()
                            used = cuda.memory_reserved()
                            if core.allocator_budget is not None:
                                free = min(free, core.allocator_budget - used)
                            if free < workspace:
                                status = "headroom"
                            else:
                                stage.captures[stage.key(batch)] = capture
                                status = "ok"
                        except TimeoutError:
                            status = "budget"
                        except cuda.OutOfMemoryError:
                            status = "oom"
                        except Exception as exc:
                            status = type(exc).__name__[:20]
                        finally:
                            del capture
                        if status != "ok":
                            cuda.empty_cache()
                        reserved = round(cuda.memory_reserved() / 2**20)
                        longest = max(longest, monotonic() - started)
                    records[stage.name].append(
                        [batch, status, round(1000 * (monotonic() - started)), reserved]
                    )
    finally:
        if config.overload_switch:
            core.set_precision("fp32")
    for stage in sides:
        if stage.captures:
            stage.install()
    return report
