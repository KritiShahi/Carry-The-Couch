"""Where finished replays are kept: a local folder (the default) or an S3 bucket.

    SIM_REPLAY_STORE=                       $SIM_DATA_DIR/replays
    SIM_REPLAY_STORE=s3://bucket/replays    S3, with the credentials and region boto3 finds by itself

An attempt always writes to a local partial file first (service/dispatcher/executor.py). Only the finished replay of
a successful job is stored, so a store never holds half a replay.

Check that a bucket can be used, with one small file that is removed again:
    python -m service.replay_store s3://bucket/replays
"""
import sys
import tempfile
import uuid
from pathlib import Path


def replay_name(job_id) -> str:
    return f"{job_id}.msgpack.zst"


class LocalReplays:
    """Replays in the folder the partial files are written to, so storing one is a rename."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def save(self, partial: Path, job_id) -> str:
        dst = self.folder / replay_name(job_id)
        Path(partial).replace(dst)
        return str(dst)

    def delete(self, location: str) -> None:
        Path(location).unlink(missing_ok=True)


class S3Replays:
    def __init__(self, url: str, client=None):
        self.bucket, _, prefix = url.removeprefix("s3://").partition("/")
        if not self.bucket:
            raise ValueError(f"no bucket name in {url!r}")
        self.prefix = prefix.strip("/")
        if client is None:
            import boto3
            from botocore.config import Config
            # Short limits: the job's result waits for the upload.
            client = boto3.client("s3", config=Config(connect_timeout=5, read_timeout=20,
                                                      retries={"mode": "standard", "total_max_attempts": 3}))
        self.s3 = client

    def save(self, partial: Path, job_id) -> str:
        key = "/".join(p for p in (self.prefix, replay_name(job_id)) if p)
        with open(partial, "rb") as f:
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=f)
        Path(partial).unlink(missing_ok=True)
        return f"s3://{self.bucket}/{key}"

    def delete(self, location: str) -> None:
        bucket, _, key = location.removeprefix("s3://").partition("/")
        self.s3.delete_object(Bucket=bucket, Key=key)


def open_store(url: str, folder):
    """The store named by SIM_REPLAY_STORE; `folder` is the local replay folder."""
    if not url:
        return LocalReplays(folder)
    if url.startswith("s3://"):
        return S3Replays(url)
    raise ValueError(f"SIM_REPLAY_STORE must be empty or s3://bucket/folder, not {url!r}")


def main() -> int:
    if len(sys.argv) != 2 or not sys.argv[1].startswith("s3://"):
        print("usage: python -m service.replay_store s3://bucket/folder", file=sys.stderr)
        return 2
    store, data = S3Replays(sys.argv[1]), uuid.uuid4().bytes
    with tempfile.TemporaryDirectory() as tmp:
        partial = Path(tmp, "check.partial")
        partial.write_bytes(data)
        location = store.save(partial, f"check-{uuid.uuid4()}")
    try:
        got = store.s3.get_object(Bucket=store.bucket, Key=location.removeprefix(f"s3://{store.bucket}/"))
        same = got["Body"].read() == data
    finally:
        store.delete(location)
    print("OK: wrote, read and removed a test file" if same else "FAILED: the file read back is different")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
