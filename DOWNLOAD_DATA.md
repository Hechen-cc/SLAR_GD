# Reproducibility assets

Download every `slar_gd_model_assets_*.zip` attached to the matching release. Each is a complete ZIP archive; all archives are required for the full archived reproduction layout.

From the project root:

```bash
python tools/restore_assets.py --archive-dir /path/to/downloaded_assets
python -B tools/check_release.py --hashes
```

The restoration tool checks archive SHA-256 hashes and file membership before writing, and verifies the restored files. Existing identical files are reused; different existing files are not overwritten.

For an optional direct download, pass `--release-base-url https://github.com/OWNER/REPOSITORY/releases/download/TAG` together with `--archive-dir`. Replace the repository and tag with the actual published release location.

Numerical data and scores retain their original content; comparison-method source and weights are excluded. This distribution uses ordinary repository files plus release attachments and does not require Git LFS.
