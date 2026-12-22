"""Trusted local administration. Passwords are entered interactively, never in argv."""
import argparse
import asyncio
import getpass
import json
import os

from sqlalchemy import select

from rag_service.chat import postgres_url
from rag_service.config import Settings
from rag_service.database import Database
from rag_service.models import Membership, Organization, User, new_id
from rag_service.security import Actor, audit, password_hash, username


async def setup_checkpoints(database):
    if database.engine.dialect.name == 'postgresql':
        from langgraph.checkpoint.postgres import PostgresSaver
        def setup():
            with PostgresSaver.from_conn_string(postgres_url(database.settings)) as saver:
                saver.setup()
        await asyncio.to_thread(setup)
    else:
        from rag_service.chat import ChatService
        from rag_service.service import Service
        chat = ChatService(Service(database, None))
        await chat.initialize()
        await chat.close()


def main():
    parser = argparse.ArgumentParser(description='团队知识库本地管理')
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('init', help='初始化独立服务数据库和会话表')
    create = subs.add_parser('create-admin', help='通过终端安全输入密码，创建系统管理员')
    create.add_argument('--username', default='admin')
    reset = subs.add_parser('reset-password', help='重置指定账号密码并撤销其全部会话')
    reset.add_argument('username')
    migrate = subs.add_parser('import-legacy', help='将旧集合复制为指定管理员的私有文档，默认只预览')
    migrate.add_argument('--owner', required=True)
    migrate.add_argument('--kb', required=True)
    migrate.add_argument('--apply', action='store_true')
    migrate.add_argument('--import-chat', action='store_true', help='同时导入旧会话为管理员的历史档案，不自动提供给模型')
    subs.add_parser('maintenance', help='清理过期会话和限流计数，清理已失效的暂存索引')
    rebuild = subs.add_parser('rebuild-index', help='停服恢复用：在新集合中重建全部当前文档')
    rebuild.add_argument('--collection', required=True)
    rebuild.add_argument('--admin', default='admin')
    rebuild.add_argument('--apply', action='store_true')
    rebuild.add_argument('--invalidate-sessions', action='store_true')
    upgrade = subs.add_parser('prepare-index', help='只在独立集合重建，不修改文档版本；默认预览')
    upgrade.add_argument('--collection', required=True)
    upgrade.add_argument('--profile', choices=['legacy', 'structured_v2'], default='structured_v2')
    upgrade.add_argument('--admin', default='admin')
    upgrade.add_argument('--manifest')
    upgrade.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    settings = Settings.from_env()
    database = Database(settings)
    try:
        if args.command == 'init':
            database.initialize()
            asyncio.run(setup_checkpoints(database))
            print('服务数据库与会话表已初始化。')
        elif args.command in ('create-admin', 'reset-password'):
            name = username(args.username)
            password = getpass.getpass('密码（至少12字符）：')
            if password != getpass.getpass('再次输入密码：'):
                parser.error('两次密码不一致')
            hashed = password_hash(password)
            with database.session() as session:
                user = session.scalar(select(User).where(User.username == name))
                if args.command == 'create-admin':
                    if user:
                        parser.error('账号已存在，请使用 reset-password')
                    user = User(id=new_id(), username=name, password_hash=hashed, superuser=True)
                    session.add(user)
                    session.flush()
                    org = Organization(id=new_id(), name='默认组织')
                    session.add(org)
                    session.flush()
                    session.add(Membership(org_id=org.id, user_id=user.id, role='admin'))
                else:
                    if not user:
                        parser.error('账号不存在')
                    from sqlalchemy import delete
                    from rag_service.models import LoginSession
                    user.password_hash, user.active = hashed, True
                    session.execute(delete(LoginSession).where(LoginSession.user_id == user.id))
                audit(session, Actor(user.id), 'local_admin.' + args.command, user.id)
                print(json.dumps({'user_id': user.id, 'username': user.username}, ensure_ascii=False))
        elif args.command == 'import-legacy':
            from rag_service.migration import import_legacy
            print(json.dumps(import_legacy(database, owner=args.owner, kb_id=args.kb,
                                          apply=args.apply, import_chat=args.import_chat), ensure_ascii=False, indent=2))
        elif args.command == 'maintenance':
            from rag_service.maintenance import maintain
            print(json.dumps(maintain(database), ensure_ascii=False, indent=2))
        elif args.command == 'rebuild-index':
            from dataclasses import replace
            from rag_service.recovery import rebuild
            target = replace(settings, collection=args.collection)
            target.validate()
            print(json.dumps(rebuild(database, target, admin=args.admin, apply=args.apply,
                                     invalidate_sessions=args.invalidate_sessions), ensure_ascii=False, indent=2))
        elif args.command == 'prepare-index':
            from dataclasses import replace
            from rag_service.index_upgrade import prepare_index
            target = replace(settings, collection=args.collection, index_profile=args.profile)
            print(json.dumps(prepare_index(database, target, admin=args.admin, apply=args.apply,
                                           manifest_path=args.manifest), ensure_ascii=False, indent=2))
    finally:
        database.close()


if __name__ == '__main__':
    main()
