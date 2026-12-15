"""Bounded, fixed-target TCP relay. No request parsing, logging, or ML imports."""

from __future__ import annotations

import asyncio
import json
import signal
import sys

TARGET = ("review", 8765)
LISTEN = ("0.0.0.0", 8765)
MAX_CONNECTIONS = 16
BUFFER_SIZE = 65536
CONNECT_TIMEOUT = 3
IDLE_TIMEOUT = 60
CONNECTION_TIMEOUT = 3600


class Gateway:
    def __init__(self):
        self.active = set()

    async def handle(self, reader, writer):
        if len(self.active) >= MAX_CONNECTIONS:
            writer.close()
            return
        task = asyncio.current_task()
        self.active.add(task)
        upstream = None
        pipes = []
        group = None
        try:
            # A bare TCP readiness connection needs no upstream lookup/connection.
            first = await asyncio.wait_for(reader.read(BUFFER_SIZE), IDLE_TIMEOUT)
            if not first:
                return
            remote, upstream = await asyncio.wait_for(asyncio.open_connection(*TARGET, limit=BUFFER_SIZE), CONNECT_TIMEOUT)
            upstream.write(first)
            await asyncio.wait_for(upstream.drain(), IDLE_TIMEOUT)
            async def copy(source, destination):
                while data := await asyncio.wait_for(source.read(BUFFER_SIZE), IDLE_TIMEOUT):
                    destination.write(data)
                    await asyncio.wait_for(destination.drain(), IDLE_TIMEOUT)
                if destination.can_write_eof():
                    destination.write_eof()
            pipes = [asyncio.create_task(copy(reader, upstream)), asyncio.create_task(copy(remote, writer))]
            group = asyncio.gather(*pipes)
            await asyncio.wait_for(group, CONNECTION_TIMEOUT)
        except BaseException:
            # Do not retain or log transport errors, addresses, or payloads.
            pass
        finally:
            for pipe in pipes:
                pipe.cancel()
            await asyncio.gather(*pipes, return_exceptions=True)
            if group is not None:
                try:
                    await group
                except BaseException:
                    pass
            for stream in (writer, upstream):
                if stream is not None:
                    try:
                        stream.close()
                        await asyncio.wait_for(stream.wait_closed(), 1)
                    except BaseException:
                        pass
            self.active.discard(task)

    async def run(self):
        stopped = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, stopped.set)
            except NotImplementedError:
                pass
        server = await asyncio.start_server(self.handle, *LISTEN, limit=BUFFER_SIZE, backlog=16)
        print(json.dumps({"status": "ready", "category": "review_gateway_ready"}), flush=True)
        try:
            await stopped.wait()
        finally:
            server.close()
            await server.wait_closed()
            tasks = list(self.active)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def main():
    if sys.argv[1:] == ["--help"]:
        print("Fixed TCP gateway: listens on 8765 and forwards only to review:8765. No target configuration.")
        return 0
    if sys.argv[1:]:
        print('{"status":"error","category":"review_gateway_invalid_input"}')
        return 2
    try:
        asyncio.run(Gateway().run())
        return 0
    except KeyboardInterrupt:
        return 0
    except BaseException:
        print('{"status":"error","category":"review_gateway_failed"}')
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
