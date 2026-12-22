"""Start one or more durable ingestion workers separately from the API."""
import argparse
from rag_service.config import Settings
from rag_service.database import Database
from rag_service.service import Service
from rag_service.vectors import MilvusIndex
from rag_service.worker import Worker


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    settings = Settings.from_env()
    database = Database(settings)
    try:
        worker = Worker(Service(database, MilvusIndex(settings)))
        if args.once:
            print('已处理任务' if worker.run_once() else '暂无待处理任务')
        else:
            worker.run()
    finally:
        database.close()
