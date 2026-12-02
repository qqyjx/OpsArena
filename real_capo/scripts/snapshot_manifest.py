#!/usr/bin/env python3
"""Snapshot a reproducibility manifest for every running/finished training run.

Writes one JSON per baseline to real_capo/results/manifest_<baseline>.json with:
  - git_sha (HEAD commit)
  - git_status (clean / dirty)
  - host_name
  - kernel_release
  - python_version
  - torch / transformers / peft versions
  - model_path + sha256(first 1MB of safetensors index) — proxy for weight version
  - all training adapters (path, sha256, mtime)
  - resume.json content (last completed ep)
  - scenario manifest (count, seed used, full scenario_id list hash)
  - GPU detected at scan time

Run periodically; idempotent. Intended for camera-ready artifact archive.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))


def git_info() -> Dict[str, str]:
    def _run(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=str(REPO), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return ""
    sha = _run(["git", "rev-parse", "HEAD"])
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    dirty = _run(["git", "status", "--porcelain"])
    return {
        "git_sha": sha,
        "git_branch": branch,
        "git_dirty": "yes" if dirty else "no",
        "git_dirty_count": str(len(dirty.splitlines())),
    }


def lib_versions() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for mod in ["torch", "transformers", "peft", "numpy", "yaml"]:
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            out[mod] = "(not installed)"
    return out


def file_sha256(path: Path, max_bytes: int = 1024 * 1024) -> str:
    """sha256 of first max_bytes (proxy hash for big files)."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            h.update(f.read(max_bytes))
        return h.hexdigest()
    except Exception:
        return ""


def adapter_manifest(ckpt_root: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not ckpt_root.exists():
        return out
    for d in sorted(ckpt_root.iterdir()):
        if not d.is_dir() or not d.name.startswith("adapter_ep"):
            continue
        sf = d / "adapter_model.safetensors"
        out.append({
            "name": d.name,
            "path": str(d.relative_to(REPO)),
            "size_bytes": sf.stat().st_size if sf.exists() else 0,
            "sha256_first_1mb": file_sha256(sf) if sf.exists() else "",
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(sf.stat().st_mtime)) if sf.exists() else "",
        })
    return out


def scenario_manifest_hash(seed: int = 42) -> Dict[str, Any]:
    """Hash of the scenario id list — guarantees reproducibility of the training schedule."""
    try:
        from real_capo.core.simulator_wrapper import CheckpointableEnv
        env = CheckpointableEnv()
        ids = [getattr(s, "scenario_id", str(i)) for i, s in enumerate(env.scenarios)]
        h = hashlib.sha256(",".join(ids).encode()).hexdigest()
        return {"count": len(ids), "id_list_sha256": h, "first_id": ids[0] if ids else "", "last_id": ids[-1] if ids else ""}
    except Exception as e:
        return {"error": str(e)}


def gpu_snapshot() -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,memory.free",
             "--format=csv,noheader,nounits"], text=True
        ).strip()
        for line in raw.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                out.append({"idx": parts[0], "name": parts[1], "uuid": parts[2],
                           "memory_total_mb": parts[3], "memory_free_mb": parts[4]})
    except Exception:
        pass
    return out


def main() -> int:
    common = {
        "snapshot_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "git": git_info(),
        "lib_versions": lib_versions(),
        "scenario_manifest": scenario_manifest_hash(),
        "gpu_snapshot": gpu_snapshot(),
        "model_path": os.environ.get("BASE_MODEL_PATH", "meta-llama/Llama-3.1-8B-Instruct"),
        "model_safetensors_sha256_first_1mb": file_sha256(
            Path(os.environ.get("BASE_MODEL_PATH", "")) / "model-00001-of-00004.safetensors"
        ),
    }

    out_dir = REPO / "real_capo" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-baseline manifest.
    targets = {
        "p2_full": REPO / "real_capo" / "checkpoints" / "p2_full",
        "p3_grpo": REPO / "real_capo" / "checkpoints" / "p3_grpo",
        "p3_rloo": REPO / "real_capo" / "checkpoints" / "p3_rloo",
        "p3_istar": REPO / "real_capo" / "checkpoints" / "p3_istar",
        "p3_sft_syn": REPO / "real_capo" / "checkpoints" / "p3_sft_syn",
        "p3_agent_r1": REPO / "real_capo" / "checkpoints" / "p3_agent_r1",
    }
    for name, ckpt_dir in targets.items():
        adapters = adapter_manifest(ckpt_dir)
        resume_file = ckpt_dir / "resume.json"
        resume_state = {}
        if resume_file.exists():
            try:
                resume_state = json.loads(resume_file.read_text())
            except Exception:
                resume_state = {"error": "could not parse resume.json"}
        manifest = {
            **common,
            "phase": name,
            "adapters": adapters,
            "n_adapters": len(adapters),
            "resume_state": resume_state,
        }
        out_path = out_dir / f"manifest_{name}.json"
        with open(out_path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[manifest] {name}: {len(adapters)} adapters | -> {out_path.relative_to(REPO)}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
