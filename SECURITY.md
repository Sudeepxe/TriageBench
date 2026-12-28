# Security

## Report a problem

Please [open an issue](https://github.com/Sudeepxe/TriageBench/issues/new) that
asks for a private contact. Leave the details out of the issue.

## What is in scope

TriageBench is a research benchmark. It runs no server, stores no user data and
needs no credentials to run. The [demo](demo/README.md) is a static page: what a
visitor types stays in their browser and is only ever displayed as text. The parts
that handle untrusted input are:

- `scripts/download_dataset.py`, which checks every download against the MD5
  pinned in `configs/dataset.yaml`. Those are the checksums Zenodo publishes.
  They catch corruption, but MD5 does not protect against a deliberate forgery.
- `scripts/prepare_data.py`, which reads part of a remote ZIP file and unpacks it
  with `7z`, checking the size and CRC. This path has no pinned checksum.
- `src/triagebench/data/csv_parser.py`, which parses text written by the public.

Issue text is passed to a local language model in Arms 2 to 4. The model can only
return a label, and anything that matches no component counts as wrong.

## Automated checks

`make audit` checks every package in `uv.lock`. GitHub Actions runs it and CodeQL
on each pull request and every Monday. [Engineering](docs/ENGINEERING.md#security)
has the details.

### Accepted finding

| Finding | Why it is accepted |
|---|---|
| CVE-2026-137940 in Pillow | No fixed release existed on 2026-12-28. It crashes a program that does ImageMath division on an untrusted image. TriageBench never opens untrusted images; Matplotlib installs Pillow. Remove the exception in the `Makefile` once a fix is released. |
