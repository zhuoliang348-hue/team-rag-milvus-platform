"""Private UUID paths. No original filename or URL can select a filesystem path."""
import hashlib
import ntpath
import re
from pathlib import Path

from rag_core import ALLOWED_EXTENSIONS
from .security import ServiceError


def safe_name(value):
    name = ntpath.basename(str(value).replace('/', '\\'))
    name = re.sub(r'[^\w.\-\u4e00-\u9fff]', '_', name)[:160]
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ServiceError(422, '仅支持 PDF、DOCX、TXT、MD')
    return name


class FileStore:
    def __init__(self, settings):
        self.root = settings.storage.resolve()
        self.limit = settings.max_upload_bytes

    def path(self, key):
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root) or Path(key).is_absolute():
            raise ServiceError(422, '文件路径不合法')
        return path

    def write(self, org, kb, document, version, name, content):
        if not content or len(content) > self.limit:
            raise ServiceError(413, '文件不能为空，且不能超过 20 MB')
        name = safe_name(name)
        for identifier in (org, kb, document, version):
            if not re.fullmatch('[a-f0-9]{32}', identifier):
                raise ServiceError(422, '资源标识不合法')
        key = f'{org}/{kb}/{document}/{version}/original{Path(name).suffix.lower()}'
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(content)
        return key, hashlib.sha256(content).hexdigest()
