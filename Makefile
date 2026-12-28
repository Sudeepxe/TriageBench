PIP_AUDIT_VERSION := 2.10.1

.PHONY: setup test lint typecheck audit verify-results benchmark-arm0 inspect-sample download-full inspect-full clean

setup:
	uv venv
	uv pip install -e ".[dev]"

test:
	uv run pytest -q

lint:
	uv run ruff check src tests scripts demo

typecheck:
	uv run mypy

# Known vulnerabilities in every package uv.lock pins, all extras included.
# CVE-2026-137940 (Pillow) has no fixed release yet. It needs ImageMath
# division on an untrusted image, which this project never does. See
# SECURITY.md.
audit:
	uv export --locked --all-extras --no-emit-project --quiet --output-file .audit-requirements.txt
	uvx pip-audit@$(PIP_AUDIT_VERSION) --requirement .audit-requirements.txt --disable-pip --require-hashes \
		--ignore-vuln CVE-2026-137940

# Rebuild the derived summaries and rescore the stored predictions. Needs no
# dataset and changes nothing.
verify-results:
	uv run python scripts/verify_reproduction.py artifacts

# Rerun Arm 0 and compare it with the published run. Needs the prepared
# dataset (docs/REPRODUCING.md) and writes only to outputs/.
benchmark-arm0:
	uv run python scripts/build_splits.py --output outputs/benchmark/splits.json
	uv run python scripts/train_baseline.py --output-dir outputs/benchmark/arm0
	uv run python scripts/verify_reproduction.py arm0 $(BENCHMARK_FLAGS) \
		--fresh-dir outputs/benchmark/arm0 --fresh-splits outputs/benchmark/splits.json

# Phase 1, step 1: validate schema/parsing against the small upstream sample
# BEFORE touching the 17GB archive. Never skip this.
inspect-sample:
	uv run python scripts/download_dataset.py sample
	uv run python scripts/download_dataset.py readme
	uv run python scripts/inspect_phase1.py \
		--input data/raw/sample_data.csv \
		--output reports/phase1_sample.json

# Phase 1, step 2: only after inspect-sample has been reviewed and passes.
# Streams *only* the Platform ZIP member over HTTP range requests (the
# archive stores each of the 9 Eclipse projects as an independent ZIP
# entry), so we never download the other 8 projects (~9GB saved) or the
# full 17.2GB archive to disk.
inspect-full:
	uv run python scripts/prepare_data.py extract-platform \
		--output data/raw/platform_full.csv
	uv run python scripts/inspect_phase1.py \
		--input data/raw/platform_full.csv \
		--output reports/phase1_platform.json \
		--product-filter Platform \
		--stated-total 122497

# Fallback: download the full 17.2GB archive (checksum-verified) if you
# need the other 8 projects too, or if range requests are unavailable.
download-full:
	uv run python scripts/download_dataset.py full_archive

clean:
	rm -rf .pytest_cache .ruff_cache
