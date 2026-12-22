"""Official Postgres saver with nonblocking calls on Windows and Linux.

Psycopg's async sockets require SelectorEventLoop on Windows, while MCP subprocesses
require ProactorEventLoop. A thread bridge lets both use the normal application loop.
"""
import asyncio

from langgraph.checkpoint.postgres import PostgresSaver


class PortablePostgresSaver(PostgresSaver):
    async def aget_tuple(self, *args, **kwargs):
        return await asyncio.to_thread(super().get_tuple, *args, **kwargs)

    async def aput(self, *args, **kwargs):
        return await asyncio.to_thread(super().put, *args, **kwargs)

    async def aput_writes(self, *args, **kwargs):
        return await asyncio.to_thread(super().put_writes, *args, **kwargs)

    async def alist(self, *args, **kwargs):
        def read():
            return list(PostgresSaver.list(self, *args, **kwargs))
        for row in await asyncio.to_thread(read):
            yield row

    async def adelete_thread(self, *args, **kwargs):
        return await asyncio.to_thread(super().delete_thread, *args, **kwargs)
