"""Opt-in pytest diagnostic for Python 3.10 IsolatedAsyncioTestCase cleanup."""

import asyncio
import sys
import unittest


def _dump(loop, nodeid):
    print("asyncio cleanup trace", nodeid, file=sys.stderr, flush=True)
    for task in asyncio.all_tasks(loop):
        coro = task.get_coro()
        chain = []
        while coro is not None:
            frame = getattr(coro, "cr_frame", None) or getattr(coro, "gi_frame", None)
            if frame:
                chain.append(f"{frame.f_code.co_filename}:{frame.f_lineno} {frame.f_code.co_name}")
            coro = getattr(coro, "cr_await", None) or getattr(coro, "gi_yieldfrom", None)
        print(task.get_name(), " -> ".join(chain), file=sys.stderr, flush=True)
    loop.call_later(5, _dump, loop, nodeid)


def pytest_runtest_setup(item):
    case = item.instance
    if isinstance(case, unittest.IsolatedAsyncioTestCase) and hasattr(case, "_setupAsyncioLoop"):
        setup = case._setupAsyncioLoop

        def traced():
            setup()
            loop = case._asyncioTestLoop
            loop.call_later(5, _dump, loop, item.nodeid)

        case._setupAsyncioLoop = traced
