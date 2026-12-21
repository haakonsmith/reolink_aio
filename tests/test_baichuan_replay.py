"""Replay (cmd_id 5), ReplaySeek (cmd_id 123) and replay stop (cmd_id 7)"""

from __future__ import annotations

import asyncio
import unittest
from contextlib import aclosing
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from reolink_aio.baichuan.baichuan import Baichuan
from reolink_aio.baichuan.tcp_protocol import BaichuanTcpClientProtocol
from reolink_aio.baichuan.util import HEADER_MAGIC
from reolink_aio.const import UNKNOWN
from reolink_aio.exceptions import InvalidContentTypeError, InvalidParameterError
from reolink_aio.typings import VOD_file

MESS_ID = (7 << 8) + 1  # mess_id 7 on channel 0
MEDIA = b"00dcH264" + bytes(range(92))  # start of a BcMedia I-frame


def frame(cmd_id: int, body: bytes, status_class: bytes, payload_offset: int = 0, mess_id: int = MESS_ID) -> bytes:
    """A Baichuan message with a 24 byte header, status_class holds the 4 bytes of the status code and message class fields"""
    return (
        bytes.fromhex(HEADER_MAGIC)
        + cmd_id.to_bytes(4, "little")
        + len(body).to_bytes(4, "little")
        + mess_id.to_bytes(4, "little")
        + status_class
        + payload_offset.to_bytes(4, "little")
        + body
    )


STATUS_0 = (0).to_bytes(2, "little") + bytes.fromhex("0000")
STATUS_400 = (400).to_bytes(2, "little") + bytes.fromhex("0000")
STAMP = (1790128892).to_bytes(4, "little")  # a wall clock second, as sent after a ReplaySeek


class TestReplayFrames(unittest.IsolatedAsyncioTestCase):
    """Replay frames carry status code 0, or a wall clock in the status code and message class fields"""

    def protocol(self, payload_streams: set[tuple[int, int]]) -> tuple[BaichuanTcpClientProtocol, Mock]:
        push = Mock()
        protocol = BaichuanTcpClientProtocol(asyncio.get_running_loop(), "test", push_callback=push, payload_streams=payload_streams)
        return protocol, push

    async def test_status_0_frame_of_a_payload_stream_is_passed_on(self) -> None:
        protocol, push = self.protocol({(5, MESS_ID)})
        data = frame(5, MEDIA, STATUS_0)
        protocol.bc_data_received(data)
        push.assert_called_once_with(5, data, 24, b"")

    async def test_stamped_frame_with_payload_offset_uses_24_byte_header(self) -> None:
        protocol, push = self.protocol({(5, MESS_ID)})
        extension = b"x" * 30
        protocol.bc_data_received(frame(5, extension + MEDIA, STAMP, payload_offset=len(extension)))
        push.assert_called_once()
        cmd_id, data_chunk, len_header, payload = push.call_args.args
        self.assertEqual((cmd_id, len_header, payload), (5, 24, MEDIA))
        self.assertEqual(data_chunk[24:], extension)

    async def test_stamped_frame_without_payload_offset_uses_20_byte_header(self) -> None:
        protocol, push = self.protocol({(5, MESS_ID)})
        data = frame(5, MEDIA, STAMP)[:20] + MEDIA  # bytes 20-24 are the start of the body
        data = data[:8] + len(MEDIA).to_bytes(4, "little") + data[12:]
        protocol.bc_data_received(data)
        push.assert_called_once()
        self.assertEqual(push.call_args.args[2], 20)

    async def test_frames_outside_a_payload_stream_are_dropped(self) -> None:
        protocol, push = self.protocol(set())
        protocol.bc_data_received(frame(5, MEDIA, STATUS_0))
        protocol.bc_data_received(frame(5, b"x" * 30 + MEDIA, STAMP, payload_offset=30))
        push.assert_not_called()

    async def test_message_after_dropped_stamped_frames_is_parsed(self) -> None:
        # replay frames keep arriving for a moment after their stop is answered, in the same read as the next message
        protocol, push = self.protocol(set())
        stamped_24 = frame(5, b"x" * 30 + MEDIA, STAMP, payload_offset=30)
        stamped_20 = frame(5, MEDIA, STAMP)[:20] + MEDIA
        stamped_20 = stamped_20[:8] + len(MEDIA).to_bytes(4, "little") + stamped_20[12:]
        push_message = frame(33, b"<?xml/>", (200).to_bytes(2, "little") + bytes.fromhex("0000"), mess_id=0)
        protocol.bc_data_received(stamped_24 + stamped_20 + push_message)
        push.assert_called_once()
        self.assertEqual(push.call_args.args[0], 33)

    async def test_unknown_message_class_fails_the_request(self) -> None:
        protocol, push = self.protocol(set())
        future = asyncio.get_running_loop().create_future()
        protocol.receive_futures[(5, MESS_ID)] = future
        protocol.bc_data_received(frame(5, MEDIA, STAMP))
        push.assert_not_called()
        self.assertIsInstance(future.exception(), InvalidContentTypeError)

    async def test_stamped_frame_of_a_stopped_replay_leaves_the_next_replay_request(self) -> None:
        protocol, push = self.protocol(set())
        future = asyncio.get_running_loop().create_future()
        protocol.receive_futures[(5, MESS_ID + 256)] = future  # the next replay, waiting for its response
        protocol.bc_data_received(frame(5, MEDIA, STAMP))  # late frame of the stopped replay
        push.assert_not_called()
        self.assertFalse(future.done())

    async def test_stamped_frame_before_the_response_of_its_replay_is_dropped(self) -> None:
        protocol, push = self.protocol({(5, MESS_ID)})
        future = asyncio.get_running_loop().create_future()
        protocol.receive_futures[(5, MESS_ID)] = future
        protocol.bc_data_received(frame(5, MEDIA, STAMP))
        push.assert_not_called()
        self.assertFalse(future.done())

    async def test_frames_of_an_other_payload_stream_are_dropped(self) -> None:
        protocol, push = self.protocol({(5, MESS_ID + 256)})
        protocol.bc_data_received(frame(5, MEDIA, STATUS_0))
        push.assert_not_called()

    async def test_error_status_of_a_payload_stream_is_dropped(self) -> None:
        protocol, push = self.protocol({(5, MESS_ID)})
        protocol.bc_data_received(frame(5, MEDIA, STATUS_400))
        push.assert_not_called()

    async def test_status_0_before_the_response_fails_the_request(self) -> None:
        protocol, push = self.protocol({(5, MESS_ID)})
        future = asyncio.get_running_loop().create_future()
        protocol.receive_futures[(5, MESS_ID)] = future
        protocol.bc_data_received(frame(5, MEDIA, STATUS_0))
        push.assert_not_called()
        self.assertIsNotNone(future.exception())


VOD = VOD_file(
    {
        "StartTime": {"year": 2026, "mon": 12, "day": 21, "hour": 19, "min": 0, "sec": 0},
        "EndTime": {"year": 2026, "mon": 12, "day": 21, "hour": 20, "min": 0, "sec": 0},
        "PlaybackTime": {"year": 2026, "mon": 12, "day": 21, "hour": 9, "min": 0, "sec": 0},
        "type": "sub",
        "name": "RecS03_DST20261221_190000_200000_0_A12345_1234",
    }
)


class TestStreamReplay(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.baichuan = Baichuan(host="127.0.0.1", username="user", password="password", http_api=SimpleNamespace(camera_uid=lambda ch: UNKNOWN))
        self.sent: list[tuple[int, str]] = []

        async def send(cmd_id: int, channel: int | None = None, body: str = "", **kwargs) -> str:
            self.sent.append((cmd_id, body))
            if cmd_id == 5:
                ((_, queue),) = [(key, queue) for key, queue in self.baichuan._payload_queue.items() if key[0] == 5]  # noqa: SLF001
                for chunk in (b"chunk1", b"chunk2"):
                    queue.put_nowait(chunk)
            return ""

        self.baichuan.send = AsyncMock(side_effect=send)  # type: ignore[method-assign]

    async def test_seek_then_replay_then_stop(self) -> None:
        async with aclosing(self.baichuan.stream_replay(2, VOD, "sub", start=datetime(2026, 12, 21, 19, 7, 21), speed=4)) as replay:
            async for chunk in replay:
                self.assertEqual(chunk, b"chunk1")
                break
        await asyncio.sleep(0)  # the stop is sent in a task

        self.assertEqual([cmd_id for cmd_id, _ in self.sent], [123, 5, 7])
        seek, replay, stop = (body for _, body in self.sent)
        for element in ("<channelId>2</channelId>", "<year>2026</year>", "<month>12</month>", "<day>21</day>", "<hour>19</hour>", "<minute>7</minute>", "<second>21</second>"):
            self.assertIn(element, seek)
        for element in (f"<Id>{VOD.file_name}</Id>", "<supportSub>1</supportSub>", "<playSpeed>4</playSpeed>", "<streamType>subStream</streamType>"):
            self.assertIn(element, replay)
        self.assertNotIn("<uid>", replay)
        self.assertIn("<name>0320261221190000</name>", stop)
        self.assertIn("<streamType>subStream</streamType>", stop)

    async def test_replay_seeks_to_the_start_of_the_file_by_default(self) -> None:
        async with aclosing(self.baichuan.stream_replay(0, VOD, "main")) as replay:
            async for _ in replay:
                break
        await asyncio.sleep(0)
        seek, replay = self.sent[0][1], self.sent[1][1]
        self.assertIn("<hour>19</hour>", seek)
        self.assertIn("<minute>0</minute>", seek)
        self.assertIn("<streamType>mainStream</streamType>", replay)
        self.assertIn("<supportSub>0</supportSub>", replay)

    async def test_unsupported_stream(self) -> None:
        with self.assertRaises(InvalidParameterError):
            async for _ in self.baichuan.stream_replay(0, VOD, "autotrack_sub"):
                pass
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
