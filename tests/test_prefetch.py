import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from engine import RealBackend


class PrefetchTests(unittest.IsolatedAsyncioTestCase):
    async def test_counts_reuse_only_when_selected_input_consumes_prefetch(self):
        backend = RealBackend(1)
        self.addCleanup(backend.close)
        body = bytearray(b"x")
        loop = asyncio.get_running_loop()
        selected = loop.create_future()
        selected.set_result((ValueError("bad jpeg"), None))
        backend.prefetch = (body, selected)
        backend.prefetch_times = {}
        with patch("engine.decode", return_value=ValueError("bad jpeg")) as decode:
            await backend._predict([body])
            await backend._predict([bytearray(body)])
        self.assertEqual(dict(backend.prefetch_counts), {"hit": 1, "miss": 1})
        decode.assert_called_once()

    async def test_selected_identity_and_evicted_result_cleanup(self):
        backend = RealBackend(1)
        self.addCleanup(backend.close)
        img = np.zeros((2, 2, 3), np.uint8)
        transform = Mock(return_value={"sample": 1})
        backend.core = SimpleNamespace(prefetch_transform=transform)
        loop = asyncio.get_running_loop()
        with patch("engine.decode", return_value=img) as decode:
            reply = loop.create_future()
            body = bytearray(b"x")
            backend.offer_prefetch(body, reply)
            backend.offer_prefetch(bytearray(b"x"), loop.create_future())
            pending, fut = backend.prefetch
            self.assertIs(pending, body)
            image, sample = await fut
            self.assertIs(image, img)
            self.assertEqual(sample, {"sample": 1})
            decode.assert_called_once_with(body)
            reply.cancel()
            await asyncio.sleep(0)
            self.assertIsNone(backend.prefetch)
