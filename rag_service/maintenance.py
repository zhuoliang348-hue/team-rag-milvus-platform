import time
from sqlalchemy import delete, select

from .models import ChatRun, Document, DocumentVersion, DownloadTicket, Export, Job, LegacyImport, LoginSession, RateBucket
from .vectors import MilvusIndex


def maintain(database, index=None):
    now = time.time()
    with database.session() as session:
        tokens = session.execute(delete(LoginSession).where(LoginSession.expires_at < now)).rowcount
        buckets = session.execute(delete(RateBucket).where(RateBucket.updated_at < now - 86400)).rowcount
        session.execute(delete(DownloadTicket).where(DownloadTicket.expires_at < now))
        session.execute(delete(Export).where(Export.expires_at < now))
        chat_runs = session.execute(delete(ChatRun).where(ChatRun.state.in_(['succeeded', 'failed', 'cancelled', 'interrupted']),
                                                        ChatRun.updated_at < now - 30 * 86400)).rowcount
        active = select(Document.active_version).where(Document.deleted.is_(False), Document.active_version.is_not(None))
        keep = set(session.scalars(select(DocumentVersion.run_id).where(DocumentVersion.id.in_(active), DocumentVersion.run_id.is_not(None))))
        keep.update(session.scalars(select(Job.lease_owner).where(Job.state == 'running', Job.lease_owner.is_not(None))))
        keep.update(session.scalars(select(LegacyImport.run_id).where(LegacyImport.complete.is_(False))))
    removed = (index or MilvusIndex(database.settings)).collect_garbage(keep, older_than=now - 86400)
    return {'expired_tokens': tokens, 'expired_rate_buckets': buckets, 'orphan_index_runs': removed,
            'expired_chat_runs': chat_runs, 'original_files_deleted': 0}
