"""安装边界：文件损坏、重复下载、错误清单、离线入口与互斥。"""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("installer", Path(__file__).resolve().parents[1] / "scripts/install.py")
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)


class InstallationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="shiyun 中文 space % ! ")
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def test_valid_download_can_be_reused_offline(self):
        source, target = self.root / "source", self.root / "out/file"
        source.write_bytes("春眠不觉晓".encode("utf-8"))
        expected = installer.fingerprint(source)
        installer.download(source.as_uri(), target, expected)
        source.unlink()
        installer.download(source.as_uri(), target, expected)
        self.assertEqual(installer.fingerprint(target), expected)

    def test_corrupt_download_keeps_previous_file_and_cleans_partial(self):
        source, target = self.root / "source", self.root / "target"
        target.write_bytes(b"valid previous model")
        expected = installer.fingerprint(target)
        source.write_bytes(b"invalid new model")
        target.write_bytes(b"previous working version")
        with patch.object(installer.time, "sleep"), self.assertRaisesRegex(ValueError, "SHA-256"):
            installer.download(source.as_uri(), target, expected)
        self.assertEqual(target.read_bytes(), b"previous working version")
        self.assertFalse(target.with_name("target.part").exists())

    def test_manifest_cannot_write_outside_runtime_allowlist(self):
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"version": installer.VERSION, "files": {"../escape.py": {}}}))
        with self.assertRaises(ValueError):
            installer.read_manifest(manifest)

    def test_native_launcher_handles_unicode_spaces_and_shell_characters(self):
        application = self.root / "诗云应用"
        application.mkdir()
        (application / "app.py").write_text(
            "from pathlib import Path\nimport sys\n"
            "Path('launched.txt').write_text(sys.argv[1], encoding='utf-8')\n", encoding="utf-8",
        )
        launcher = installer.write_launchers(self.root, Path(sys.executable), application)
        command = [str(launcher), "中文参数"]
        if sys.platform == "win32":
            command = ["cmd.exe", "/d", "/c", *command]
        subprocess.run(command, cwd=self.root.parent, check=True, timeout=30)
        self.assertEqual((application / "launched.txt").read_text(encoding="utf-8"), "中文参数")

    def test_lock_prevents_concurrent_install_and_releases_after_exit(self):
        with installer.installation_lock(self.root):
            with self.assertRaises(RuntimeError):
                with installer.installation_lock(self.root):
                    self.fail("第二个安装不应取得锁")
        with installer.installation_lock(self.root):
            pass


if __name__ == "__main__":
    unittest.main()
