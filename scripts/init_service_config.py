"""Create configuration only when absent; never overwrite existing secrets."""
import argparse
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['local', 'docker'], default='local')
    args = parser.parse_args()
    target = ROOT / '.service.env'
    if target.exists():
        parser.error('.service.env 已存在，请手工合并配置，避免覆盖已有密钥')
    template = ROOT / ('service.env.example' if args.mode == 'local' else 'deploy/service.env.example')
    content = template.read_text(encoding='utf-8')
    content = content.replace('REPLACE_WITH_A_LONG_RANDOM_PASSWORD', secrets.token_hex(32))
    content = content.replace('REPLACE_WITH_A_DIFFERENT_LONG_RANDOM_PASSWORD', secrets.token_hex(32))
    with target.open('x', encoding='utf-8') as stream:
        stream.write(content)
    os.chmod(target, 0o600)
    print('已生成 .service.env；Docker 数据库密码已随机生成。管理员登录密码仍通过 create-admin 安全输入。')


if __name__ == '__main__':
    main()
