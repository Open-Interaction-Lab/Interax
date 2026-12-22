# Remote storage mount providers

English | [中文](README.zh-CN.md)

This package adapts remote storage connections. Model providers live in `interax_work/models/`.

- `base.py` defines the storage contract.
- `s3.py` and `s3_files.py` support S3 mounts and files.
- `gcs.py` supports Google Cloud Storage.
- `azure_blob.py` supports Azure Blob Storage.
- `r2.py` supports Cloudflare R2.
- `box.py` supports Box.
- `__init__.py` exports providers.

The host supplies dependencies, credentials, and mount scope for its selected storage service.
