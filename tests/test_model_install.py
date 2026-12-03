import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_STORED

import scripts.convnext_model as installer


class ModelInstallerTests(unittest.TestCase):
    def test_bundle_roundtrip_raw_install_and_idempotency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = b'tiny fixture representing exact trained bytes'
            source = root / 'source.pt'
            source.write_bytes(weights)
            with patch.multiple(installer, CHECKPOINT_BYTES=len(weights),
                                CHECKPOINT_SHA256=hashlib.sha256(weights).hexdigest()):
                bundle = root / 'model.zip'
                installer.pack(source, bundle)
                target = root / 'installed/best.pt'
                result = installer.install(bundle, target)
                self.assertFalse(result['already_present'])
                self.assertEqual(target.read_bytes(), weights)
                self.assertTrue(installer.install(None, target)['already_present'])
                raw = root / 'raw/best.pt'
                installer.install(source, raw)
                self.assertEqual(raw.read_bytes(), weights)
                downloads = root / 'home/Downloads'
                downloads.mkdir(parents=True)
                (downloads / 'convnext_S002.zip').write_bytes(bundle.read_bytes())
                with patch.object(installer.Path, 'home', return_value=root / 'home'):
                    found = root / 'auto/best.pt'
                    installer.install(None, found)
                    self.assertEqual(found.read_bytes(), weights)

    def test_wrong_bytes_and_existing_models_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'wrong.pt'
            source.write_bytes(b'wrong weights')
            target = root / 'installed/best.pt'
            with self.assertRaises(ValueError):
                installer.install(source, target)
            self.assertFalse(target.exists())
            self.assertFalse(list(target.parent.glob('.convnext-*')))
            target.write_bytes(b'keep existing file')
            with self.assertRaisesRegex(ValueError, 'left unchanged'):
                installer.install(source, target)
            self.assertEqual(target.read_bytes(), b'keep existing file')

    def test_extra_zip_paths_and_corrupt_payload_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good = b'correct fixture'
            with patch.multiple(installer, CHECKPOINT_BYTES=len(good),
                                CHECKPOINT_SHA256=hashlib.sha256(good).hexdigest()):
                for malicious_path in (None, '../outside.pt'):
                    bundle = root / ('corrupt.zip' if malicious_path is None else 'extra.zip')
                    with ZipFile(bundle, 'w', compression=ZIP_STORED) as archive:
                        archive.writestr('best.pt', b'x' * len(good))
                        archive.writestr('manifest.json', json.dumps(installer.manifest()))
                        archive.writestr('START_HERE.txt', 'fixture')
                        if malicious_path:
                            archive.writestr(malicious_path, 'bad')
                    target = root / bundle.stem / 'best.pt'
                    with self.assertRaises(ValueError):
                        installer.install(bundle, target)
                    self.assertFalse(target.exists())
                    self.assertFalse(list(target.parent.glob('.convnext-*')))
                    self.assertFalse((root / 'outside.pt').exists())


if __name__ == '__main__':
    unittest.main()
