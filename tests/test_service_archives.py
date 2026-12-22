import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from scripts.service_backup import validate_archive


class BackupFormatTests(unittest.TestCase):
    def test_backup_rejects_traversal_and_links(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'files.tar'
            for name, kind in [('files/../../escape', tarfile.REGTYPE),
                               ('/files/absolute', tarfile.REGTYPE), ('files/link', tarfile.SYMTYPE)]:
                with tarfile.open(path, 'w') as archive:
                    item = tarfile.TarInfo(name)
                    item.type = kind
                    archive.addfile(item, io.BytesIO())
                with self.assertRaises(ValueError):
                    validate_archive(path)
            with tarfile.open(path, 'w') as archive:
                item = tarfile.TarInfo('files/a/b.md')
                item.size = 2
                archive.addfile(item, io.BytesIO(b'ok'))
            validate_archive(path)
