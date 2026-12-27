"""Where replays go: a local folder or S3. S3 is a stub that checks every request, so no account is needed."""
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import boto3  # noqa: E402
from botocore.exceptions import ClientError  # noqa: E402
from botocore.stub import ANY, Stubber  # noqa: E402

from service.replay_store import LocalReplays, S3Replays, open_store  # noqa: E402


class TestReplayStore(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.partial = self.dir / "j1.a1.partial"
        self.partial.write_bytes(b"replay")

    def s3(self, url="s3://bucket/replays"):
        client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
        stub = Stubber(client)
        stub.activate()
        self.addCleanup(stub.deactivate)
        return S3Replays(url, client), stub

    def test_local_save_and_delete(self):
        store = open_store("", self.dir)
        self.assertIsInstance(store, LocalReplays)
        location = store.save(self.partial, "j1")
        self.assertEqual(Path(location).read_bytes(), b"replay")
        self.assertFalse(self.partial.exists())
        store.delete(location)
        store.delete(location)      # already gone: no error
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_s3_save_and_delete(self):
        store, stub = self.s3()
        where = {"Bucket": "bucket", "Key": "replays/j1.msgpack.zst"}
        stub.add_response("put_object", {}, {**where, "Body": ANY})
        stub.add_response("delete_object", {}, where)
        location = store.save(self.partial, "j1")
        self.assertEqual(location, "s3://bucket/replays/j1.msgpack.zst")
        self.assertFalse(self.partial.exists())
        store.delete(location)
        stub.assert_no_pending_responses()

    def test_s3_failure_is_raised(self):
        store, stub = self.s3("s3://bucket")
        stub.add_client_error("put_object", "AccessDenied")
        with self.assertRaises(ClientError):
            store.save(self.partial, "j1")

    def test_unknown_store_is_refused(self):
        for bad in ("gs://bucket/replays", "/data/replays", "s3://"):
            with self.assertRaises(ValueError, msg=bad):
                open_store(bad, self.dir)


if __name__ == "__main__":
    unittest.main()
