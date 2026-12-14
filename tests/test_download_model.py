import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import download_model as dm


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = self.root / "models"
        self.models.mkdir()
        for key, path in (("ROOT", self.root), ("MODELS", self.models)):
            override = patch.object(dm, key, path)
            override.start()
            self.addCleanup(override.stop)
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as out:
            out.writestr("weights", b"fixture")
        self.data = archive.getvalue()
        self.args = ("test.pt", len(self.data), hashlib.sha256(self.data).hexdigest())
        self.target = self.models / "test.pt"
        self.partial = self.models / "test.pt.partial"

    @patch("download_model.urllib.request.urlopen")
    def test_resume_and_reuse_checked_weights(self, get):
        self.partial.write_bytes(self.data[:8])
        response = io.BytesIO(self.data[8:])
        response.status = 206
        n = len(self.data)
        response.headers = {"Content-Range": f"bytes 8-{n-1}/{n}"}
        get.return_value = response
        meta = dm.download(*self.args)
        self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=8-")
        self.assertFalse(self.partial.exists())
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(dm.download(*self.args), meta)
        get.assert_called_once()

    @patch("download_model.urllib.request.urlopen")
    def test_server_ignores_range(self, get):
        self.partial.write_bytes(b"old")
        get.return_value = io.BytesIO(self.data)
        get.return_value.status = 200
        dm.download(*self.args)
        self.assertEqual(self.target.read_bytes(), self.data)

    @patch("download_model.urllib.request.urlopen")
    def test_mismatch_never_replaces_existing_file(self, get):
        get.return_value = io.BytesIO(self.data)
        get.return_value.status = 200
        with self.assertRaisesRegex(ValueError, "Invalid download"):
            dm.download("test.pt", len(self.data), "0" * 64)
        self.assertFalse(self.target.exists())
        self.target.write_bytes(b"previous")
        with self.assertRaisesRegex(ValueError, "Invalid existing"):
            dm.download(*self.args)
        self.assertEqual(self.target.read_bytes(), b"previous")
        get.assert_called_once()

    @patch("download_model.subprocess.run")
    def test_yoloe_only_downloads_sources_unless_export_requested(self, run):
        for name, _, _ in dm.YOLOE:
            (self.models / name).write_bytes(self.data)
        sources = [(name, *self.args[1:]) for name, _, _ in dm.YOLOE]
        with patch.object(dm, "YOLOE", sources), patch("sys.argv", ["download_model.py", "--yoloe"]):
            dm.main()
        run.assert_not_called()

    @patch("download_model.subprocess.run")
    def test_export_uses_verified_model_directory(self, run):
        for name, _, _ in dm.YOLOE:
            (self.models / name).write_bytes(self.data)
        sources = [(name, *self.args[1:]) for name, _, _ in dm.YOLOE]
        (self.models / dm.ONNX_NAME).write_bytes(b"mock graph")
        with patch.object(dm, "YOLOE", sources), patch.object(dm, "export_python", return_value="python"), \
                patch("sys.argv", ["download_model.py", "--yoloe", "--export"]):
            dm.main()
        run.assert_called_once_with(["python", self.root / "src/export_onnx.py", "--yoloe"],
                                    cwd=self.models, check=True)
