import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from config import flag


class FileBatches:
    """Prepare at most one future batch on a CPU thread."""

    def __init__(self, core):
        self.core = core
        self.pool = ThreadPoolExecutor(1) if flag("PIPELINE_PREFETCH") else None
        self.future = None

    def prepare(self, paths):
        from preprocess import decode

        rows = []
        indices = []
        for path in paths:
            try:
                image = decode(path.read_bytes())
                if not isinstance(image, np.ndarray):
                    raise ValueError("invalid JPEG")
                indices.append(len(rows))
                rows.append(image)
            except (OSError, ValueError) as exc:
                rows.append(ValueError(f"{path.name}: {exc}"))
        if indices:
            try:
                items = self.core.prepare_images([rows[i] for i in indices])
            except (ValueError, RuntimeError) as exc:
                if len(indices) == 1:
                    rows[indices[0]] = exc
                    return rows
                for i in indices:
                    try:
                        rows[i] = self.core.prepare_images([rows[i]])[0]
                    except (ValueError, RuntimeError) as error:
                        rows[i] = error
            else:
                for i, item in zip(indices, items, strict=True):
                    rows[i] = item
        return rows

    def take(self, paths, following):
        images = self.future.result() if self.future else self.prepare(paths)
        self.future = self.pool.submit(self.prepare, following) if following else None
        return images

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)


def main(core_factory, precisions, stage):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--precision", choices=precisions, default="fp32")
    parser.add_argument("--limit", type=int, help="Process the first N sorted JPEGs")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.batch < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch and limit must be positive")
    from preprocess import decode

    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"})[
        : args.limit
    ]
    if not paths:
        parser.error("No JPEG images found")
    core = core_factory(args.precision)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    failed_inputs = 0
    with args.out.open("w", encoding="utf-8") as output, FileBatches(core) as reader:
        for offset in range(0, len(paths), args.batch):
            chunk = paths[offset : offset + args.batch]
            timings = {} if args.timing else None
            if reader.pool:
                images = reader.take(chunk, paths[offset + args.batch : offset + 2 * args.batch])
            else:
                buffers = [p.read_bytes() for p in chunk]
                with stage(timings, "decode"):
                    images = [decode(b) for b in buffers]
                    for path, image in zip(chunk, images):
                        if not isinstance(image, np.ndarray):
                            raise ValueError(f"Invalid JPEG: {path}")
            if reader.pool and any(isinstance(img, Exception) for img in images):
                valid = [img for img in images if not isinstance(img, Exception)]
                predictions = iter(core.predict(valid, timings) if valid else [])
                results = [
                    dict(error=str(img)) if isinstance(img, Exception) else next(predictions)
                    for img in images
                ]
                failed_inputs += len(images) - len(valid)
            else:
                results = core.predict(images, timings)
            for path, result in zip(chunk, results, strict=True):
                if isinstance(result, Exception):
                    failed_inputs += 1
                    result = dict(error=str(result))
                output.write(
                    json.dumps(dict(file=path.name, **result), separators=(",", ":")) + "\n"
                )
            if args.timing:
                print(
                    json.dumps(dict(event="batch", offset=offset, size=len(chunk), ms=timings)),
                    flush=True,
                )
    if failed_inputs:
        raise SystemExit(f"{failed_inputs} input(s) failed; see output error rows")
