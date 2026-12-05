import os
import re
import threading
from collections import Counter, deque


class NativeLog:
    def __init__(self):
        self.lock = threading.Lock()
        self.counts: Counter = Counter()
        self.recent: deque = deque(maxlen=8)
        self.first: dict = {}
        self.seen: set = set()

    def observe(self, source: str, line: str) -> None:
        if not line:
            return
        kind = re.search(r"cuda|cudnn|cublas|driver|warning|error|jpeg|runtime", line, re.I)
        key = source + "." + (kind.group().lower() if kind else "message")
        with self.lock:
            self.counts[key] += 1
            self.recent.append(dict(source=source, message=line))
            if key not in self.seen:
                self.seen.add(key)
                self.first[key] = line

    def read(self, fd: int, source: str) -> None:
        with os.fdopen(fd, "rb") as stream:
            while raw := stream.readline(4096):
                self.observe(source, raw.decode("utf-8", "replace").rstrip("\r\n"))

    def capture(self) -> None:
        for fd, source in ((1, "stdout"), (2, "stderr")):
            read, write = os.pipe()
            os.dup2(write, fd)
            os.close(write)
            threading.Thread(target=self.read, args=(read, source), daemon=True).start()

    def snapshot(self, recent: bool = False) -> dict:
        with self.lock:
            fields = dict(counts=dict(self.counts), first=self.first.copy())
            if recent:
                fields["recent"] = list(self.recent)
            self.counts.clear()
            self.first.clear()
            return fields
