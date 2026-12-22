# 远程存储挂载 Provider

[English](README.md) | 中文

这里的 Provider 表示远程存储连接；模型 Provider 位于 interax_work/models。

- `base.py`：存储适配基础契约。
- `s3.py`、`s3_files.py`：S3 挂载与文件处理。
- `gcs.py`：Google Cloud Storage 适配。
- `azure_blob.py`：Azure Blob Storage 适配。
- `r2.py`：Cloudflare R2 适配。
- `box.py`：Box 适配。
- `__init__.py`：Provider 入口。

使用某存储时由宿主提供对应依赖、凭据和授权范围，保留远程挂载安全校验。
