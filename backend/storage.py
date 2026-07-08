"""Document storage — AWS S3 with transparent local fallback.

If S3_BUCKET (and AWS credentials) are configured, uploaded documents are
archived to S3 under documents/<filename>. Otherwise they are kept in a local
./uploads directory so the app works out of the box in development.
"""

import logging
import os
from pathlib import Path

logger = logging.getLogger("finqa.storage")

UPLOAD_DIR = Path(__file__).parent / "uploads"
S3_PREFIX = "documents/"


def _s3_bucket() -> str | None:
    return os.getenv("S3_BUCKET") or None


def save_document(filename: str, data: bytes) -> str:
    """Persist the raw document; returns a storage URI (s3:// or file path)."""
    bucket = _s3_bucket()
    if bucket:
        import boto3  # imported lazily so the app runs without AWS deps configured
        from botocore.exceptions import BotoCoreError, ClientError

        key = f"{S3_PREFIX}{filename}"
        try:
            boto3.client("s3").put_object(Bucket=bucket, Key=key, Body=data)
            logger.info("Uploaded %s to s3://%s/%s", filename, bucket, key)
            return f"s3://{bucket}/{key}"
        except (BotoCoreError, ClientError) as e:
            logger.warning("S3 upload failed (%s) — falling back to local storage", e)

    UPLOAD_DIR.mkdir(exist_ok=True)
    path = UPLOAD_DIR / filename
    path.write_bytes(data)
    return str(path)


def storage_backend() -> str:
    return "s3" if _s3_bucket() else "local"
