"""Independent chat consumer. PostgreSQL owns queue admission and run leases."""
import asyncio
import os

from rag_service.chat import ChatService
from rag_service.chat_runs import ChatRuns
from rag_service.config import Settings
from rag_service.database import Database, SCHEMA_VERSION
from rag_service.models import SchemaVersion
from rag_service.service import Service
from rag_service.vectors import MilvusIndex


async def main():
    settings = Settings.from_env()
    db = Database(settings)
    with db.session() as session:
        if session.get(SchemaVersion, 1).version != SCHEMA_VERSION:
            raise RuntimeError('Run service_manage.py init before starting the chat worker')
    chat = ChatService(Service(db, MilvusIndex(settings)))
    await chat.initialize()
    runs = ChatRuns(chat.service, chat, asyncio.Semaphore(int(os.getenv('SERVICE_CHAT_CONCURRENCY', '4'))))
    try:
        while True:
            if not await runs.dispatch():
                await asyncio.sleep(.5)
    finally:
        try:
            await runs.close()
            await chat.close()
        finally:
            try:
                await asyncio.to_thread(chat.service.index.close)
            finally:
                db.close()


if __name__ == '__main__':
    asyncio.run(main())
