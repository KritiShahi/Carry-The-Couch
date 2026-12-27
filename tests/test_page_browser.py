"""The whole service in a real browser: the built page, the API, the dispatcher with a local Ray, PostgreSQL and Valkey.
Runs frontend/e2e with Playwright. Skipped when Docker is not running; needs `npm ci`, `npm run build` and Playwright's
Chromium (scripts/ci.sh sees to all three).
"""
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from service.simcore.config import DEFAULT_MODEL_PATH  # noqa: E402
from service_infra import infra, reset  # noqa: E402

FRONTEND = PROJECT_ROOT / "frontend"
BIN = FRONTEND / "node_modules" / ".bin"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(DEFAULT_MODEL_PATH.exists(), "serving model not found")
class TestPageInBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db_url, vk_url = infra()
        reset(db_url, vk_url)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        api, page = free_port(), free_port()
        cls.url = f"http://127.0.0.1:{page}"
        env = {**os.environ, "DATABASE_URL": db_url, "VALKEY_URL": vk_url, "RAY_ADDRESS": "", "SIM_DATA_DIR": cls.tmp.name,
               "SIM_MAX_CONCURRENT": "1", "SIM_WARM_POOL": "1", "SIM_DISPATCHER_METRICS_PORT": str(free_port()),
               "SIM_API_METRICS_PORT": str(free_port()),
               "SIM_API_URL": f"http://127.0.0.1:{api}"}
        cls.start("api", env, sys.executable, "-m", "uvicorn", "service.api.app:app", "--port", str(api))
        cls.start("dispatcher", env, sys.executable, "-m", "service.dispatcher.main")
        cls.start("page", env, str(BIN / "vite"), "preview", "--host", "127.0.0.1", "--port", str(page), "--strictPort",
                  cwd=FRONTEND)
        cls.wait_for(f"{cls.url}/api/readyz")

    @classmethod
    def start(cls, name, env, *cmd, cwd=PROJECT_ROOT):
        out = open(Path(cls.tmp.name, f"{name}.log"), "w")
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT)

        def stop():
            p.send_signal(signal.SIGTERM)      # the dispatcher also stops its Ray
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            out.close()
        cls.addClassCleanup(stop)

    @classmethod
    def logs(cls) -> str:
        return "\n".join(f"--- {f.name}\n{f.read_text()[-3000:]}" for f in sorted(Path(cls.tmp.name).glob("*.log")))

    @classmethod
    def wait_for(cls, url, timeout=60):
        deadline = time.monotonic() + timeout
        while True:
            try:
                urllib.request.urlopen(url, timeout=2)
                return
            except OSError as e:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"{url} did not answer: {e}\n{cls.logs()}") from e
                time.sleep(0.3)

    def test_submit_watch_and_result(self):
        r = subprocess.run([str(BIN / "playwright"), "test"], cwd=FRONTEND, capture_output=True, text=True, timeout=240,
                           env={**os.environ, "E2E_URL": self.url})
        self.assertEqual(r.returncode, 0, f"{r.stdout}\n{r.stderr}\n{self.logs()}")


if __name__ == "__main__":
    unittest.main()
