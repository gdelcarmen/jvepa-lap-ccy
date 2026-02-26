#!/usr/bin/env python3
"""
V-JEPA 2 Surgical Study — Local Dashboard Backend
═══════════════════════════════════════════════════

JarvisOS Module Pattern v1
─────────────────────────
This server is the canonical template for a JarvisOS project module.
Every future module (MARCUS, FearWeb, kWeath, etc.) follows this exact pattern:

  1. Config block          — paths, env vars, external service URLs
  2. FastAPI app           — single instance, no magic
  3. ConnectionManager     — WebSocket broadcast to all open UI tabs
  4. stream_process()      — the universal "run a script and tail its logs" function
  5. API routes (namespaced):
       GET  /api/status         → live system health
       GET  /api/architecture   → self-documentation of this module (JarvisOS standard)
       GET  /api/files          → live file tree for this project
       POST /api/run/<step>     → spawn a process
       POST /api/stop/<step>    → kill a process
       GET  /api/results/<aim>  → fetch saved results
       GET  /api/mechanics      → deep runtime introspection
       POST /api/ask-jarvis     → gateway → JARVIS → Discord
  6. WebSocket /ws/logs    → real-time log streaming to UI

How to copy this pattern for a new JarvisOS module:
  1. Copy this file to your-project/ui/server.py
  2. Update Config block (paths, step names)
  3. Add your run routes (each calls stream_process with your script command)
  4. Copy index.html, update sidebar steps and views
  5. Register the module in JarvisOS (port assignment, nav entry)
"""

import asyncio
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

# ─── Config ───────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
VENV_PYTHON = str(BASE_DIR / ".venv" / "bin" / "python")
SCRIPTS_DIR = BASE_DIR / "scripts"
STUDY_DIR = Path("/mnt/g/Research/cholec80_study")
VIDEO_DIR = Path("/mnt/g/Research/cholec80/videos")
ANNOT_DIR = Path("/mnt/g/Research/cholec80/phase_annotations")
RESULTS_DIR = BASE_DIR / "results"

# Discord webhook for "Ask JARVIS" — #jarvis-main
def _load_webhook_url() -> str:
    # 1. Check environment variable
    url = os.environ.get("DISCORD_WEBHOOK_URL", "")
    if url:
        return url
    # 2. Check .env file in project root
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("DISCORD_WEBHOOK_URL="):
                return line.split("=", 1)[1].strip()
    return ""

DISCORD_WEBHOOK_URL = _load_webhook_url()
DISCORD_CHANNEL_ID = "1466914404116467836"  # #jarvis-main
print(f"[config] Webhook loaded: {'YES (' + DISCORD_WEBHOOK_URL[:40] + '...)' if DISCORD_WEBHOOK_URL else 'NO — Ask JARVIS will use clipboard fallback'}")

# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(title="V-JEPA 2 Study Dashboard")

# Active process tracking
running_processes: dict[str, subprocess.Popen] = {}


# ─── WebSocket log streamer ────────────────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, msg: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


async def stream_process(step_id: str, cmd: list[str], env: dict = None):
    """Run a subprocess and stream its output line-by-line over WebSocket."""
    proc_env = {**os.environ, **(env or {})}
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=proc_env,
    )
    running_processes[step_id] = proc

    await manager.broadcast({"type": "step_start", "step": step_id,
                               "ts": datetime.now().isoformat()})
    # Notify Discord that step started (for GPU steps)
    if step_id in ("embed", "quick_test"):
        _post_to_discord(f"▶ **{step_id}** started | GPU: {_gpu_summary()}", username="JARVIS Dashboard")

    log_tail: list[str] = []  # keep last 20 lines for error reporting

    try:
        for line in iter(proc.stdout.readline, ""):
            if line:
                stripped = line.rstrip()
                await manager.broadcast({"type": "log", "step": step_id, "line": stripped})
                log_tail.append(stripped)
                if len(log_tail) > 20:
                    log_tail.pop(0)
                await asyncio.sleep(0)  # yield to event loop
        proc.wait()
    finally:
        running_processes.pop(step_id, None)
        exit_code = proc.returncode or 0
        await manager.broadcast({
            "type": "step_done",
            "step": step_id,
            "exit_code": exit_code,
            "ts": datetime.now().isoformat(),
        })

        # Auto-alert Discord on any failure
        if exit_code != 0:
            tail_text = "\n".join(log_tail[-10:])
            _post_to_discord(
                f"⚠️ **{step_id} FAILED** (exit {exit_code})\n"
                f"```\n{tail_text[-1500:]}\n```\n"
                f"Fix needed before proceeding.",
                username="JARVIS Dashboard"
            )
        elif step_id in ("embed", "quick_test"):
            _post_to_discord(
                f"✅ **{step_id} PASSED** | GPU run complete",
                username="JARVIS Dashboard"
            )


def _gpu_summary() -> str:
    """Quick GPU memory snapshot for Discord alerts."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=3
        ).strip()
        parts = [x.strip() for x in out.split(",")]
        return f"{parts[0]}/{parts[1]}MB VRAM, {parts[2]}% util"
    except Exception:
        return "GPU status unknown"


# ─── API Routes ────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = Path(__file__).parent / "index.html"
    return HTMLResponse(html_path.read_text())


@app.get("/api/status")
async def get_status():
    """Return GPU status, disk space, and file existence."""
    # GPU
    try:
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5
        ).strip()
        gpu_parts = [x.strip() for x in gpu_out.split(",")]
        gpu = {
            "name": gpu_parts[0],
            "used_mb": int(gpu_parts[1]),
            "total_mb": int(gpu_parts[2]),
            "utilization": int(gpu_parts[3]),
        }
    except Exception:
        gpu = None

    # Disk
    try:
        import shutil
        du = shutil.disk_usage("/mnt/g")
        disk = {"free_gb": round(du.free / 1e9, 1), "total_gb": round(du.total / 1e9, 1)}
    except Exception:
        disk = None

    # File existence checks
    files = {
        "videos": VIDEO_DIR.exists() and len(list(VIDEO_DIR.glob("*.mp4"))) > 0,
        "annotations": ANNOT_DIR.exists(),
        "study_embeddings": (STUDY_DIR / "all_clips_meta.json").exists(),
        "aim1_results": (RESULTS_DIR / "aim1_temporal_order" / "aim1_results.json").exists(),
        "aim2_results": (RESULTS_DIR / "aim2_retrieval" / "aim2_results.json").exists(),
        "aim3_results": (RESULTS_DIR / "aim3_plausibility" / "aim3_results.json").exists(),
    }

    n_embedded = 0
    if STUDY_DIR.exists():
        n_embedded = len(list((STUDY_DIR / "embeddings").glob("*.npy"))) if (STUDY_DIR / "embeddings").exists() else 0

    return {
        "gpu": gpu,
        "disk": disk,
        "files": files,
        "n_embedded_videos": n_embedded,
        "running": list(running_processes.keys()),
    }


@app.get("/api/results/{aim}")
async def get_results(aim: str):
    """Load and return results JSON for a given aim."""
    aim_map = {
        "aim1": RESULTS_DIR / "aim1_temporal_order" / "aim1_results.json",
        "aim2": RESULTS_DIR / "aim2_retrieval" / "aim2_results.json",
        "aim3": RESULTS_DIR / "aim3_plausibility" / "aim3_results.json",
    }
    path = aim_map.get(aim)
    if path and path.exists():
        return json.loads(path.read_text())
    return {}


@app.post("/api/run/dry-run")
async def run_dry_run(params: dict):
    """Run dry-run validation (no GPU)."""
    cmd = [
        VENV_PYTHON, str(SCRIPTS_DIR / "build_study_dataset.py"),
        "--video_dir", str(VIDEO_DIR),
        "--annot_dir", str(ANNOT_DIR),
        "--output_dir", str(STUDY_DIR),
        "--clip_sec", str(params.get("clip_sec", 5)),
        "--clip_stride_sec", str(params.get("clip_stride_sec", 2)),
        "--n_frames", str(params.get("n_frames", 64)),
        "--dry_run",
        "--max_clips_per_video", str(params.get("max_clips_per_video", 3)),
    ]
    asyncio.create_task(stream_process("dry_run", cmd))
    return {"status": "started", "step": "dry_run"}


@app.post("/api/run/embed")
async def run_embed(params: dict):
    """Run full embedding extraction (GPU-intensive). Requires explicit confirmation."""
    if not params.get("confirmed"):
        return {"status": "error", "message": "GPU run requires confirmed=true"}

    cmd = [
        VENV_PYTHON, str(SCRIPTS_DIR / "build_study_dataset.py"),
        "--video_dir", str(VIDEO_DIR),
        "--annot_dir", str(ANNOT_DIR),
        "--output_dir", str(STUDY_DIR),
        "--clip_sec", str(params.get("clip_sec", 5)),
        "--clip_stride_sec", str(params.get("clip_stride_sec", 2)),
        "--n_frames", str(params.get("n_frames", 64)),
        "--batch_size", str(params.get("batch_size", 4)),
    ]
    asyncio.create_task(stream_process("embed", cmd))
    return {"status": "started", "step": "embed"}


@app.post("/api/run/quick-test")
async def run_quick_test(params: dict):
    """
    Quick GPU smoke test: 3 videos, 3 clips each = 9 total.
    ~2-4 minutes. Validates model loads, VRAM fits, embeddings save correctly.
    """
    test_output = STUDY_DIR.parent / "cholec80_study_test"
    cmd = [
        VENV_PYTHON, str(SCRIPTS_DIR / "build_study_dataset.py"),
        "--video_dir", str(VIDEO_DIR),
        "--annot_dir", str(ANNOT_DIR),
        "--output_dir", str(test_output),
        "--clip_sec", str(params.get("clip_sec", 5)),
        "--clip_stride_sec", str(params.get("clip_stride_sec", 10)),   # wide stride = fewer clips
        "--n_frames", str(params.get("n_frames", 64)),
        "--batch_size", str(params.get("batch_size", 4)),
        "--max_videos", "3",
        "--max_clips_per_video", "3",
    ]
    asyncio.create_task(stream_process("quick_test", cmd))
    return {"status": "started", "step": "quick_test",
            "info": "3 videos × 3 clips = 9 total. ~2-4 min. Output: cholec80_study_test/"}


@app.post("/api/run/probe/{aim}")
async def run_probe(aim: str, params: dict):
    """Run one of the three probes (CPU-only, fast)."""
    if aim == "aim1":
        cmd = [
            VENV_PYTHON, str(SCRIPTS_DIR / "probe_temporal_order.py"),
            "--study_dir", str(STUDY_DIR),
            "--delta_bins"] + [str(d) for d in params.get("delta_bins", [1, 2, 5, 10, 20, 50])] + [
            "--n_pairs", str(params.get("n_pairs", 30000)),
            "--output_dir", str(RESULTS_DIR / "aim1_temporal_order"),
        ]
    elif aim == "aim2":
        cmd = [
            VENV_PYTHON, str(SCRIPTS_DIR / "probe_retrieval.py"),
            "--study_dir", str(STUDY_DIR),
            "--deltas"] + [str(d) for d in params.get("deltas", [1, 2, 5, 10, 20])] + [
            "--pool_size", str(params.get("pool_size", 20)),
            "--n_queries", str(params.get("n_queries", 5000)),
            "--output_dir", str(RESULTS_DIR / "aim2_retrieval"),
        ]
    elif aim == "aim3":
        cmd = [
            VENV_PYTHON, str(SCRIPTS_DIR / "probe_plausibility.py"),
            "--study_dir", str(STUDY_DIR),
            "--n_per_class", str(params.get("n_per_class", 2000)),
            "--output_dir", str(RESULTS_DIR / "aim3_plausibility"),
        ]
    else:
        return {"status": "error", "message": f"Unknown aim: {aim}"}

    asyncio.create_task(stream_process(aim, cmd))
    return {"status": "started", "step": aim}


@app.post("/api/stop/{step_id}")
async def stop_step(step_id: str):
    """Kill a running process."""
    proc = running_processes.get(step_id)
    if proc:
        proc.terminate()
        return {"status": "stopped", "step": step_id}
    return {"status": "not_running"}


GATEWAY_URL = "http://localhost:18789/v1/chat/completions"
GATEWAY_TOKEN = "bfba788063551d12aeaf2d45b0d75f24a52701f38993dd93"

JARVIS_SYSTEM_PROMPT = """You are JARVIS, Gabriel del Carmen's AI assistant. You are responding to a message sent from the V-JEPA 2 Surgical Study Dashboard — a local web UI for running a zero-shot surgical video understanding experiment using V-JEPA 2 on the Cholec80 dataset.

The study has 3 aims:
1. Temporal Directionality — can V-JEPA 2 embeddings predict which clip comes later?
2. Near-Future Retrieval — retrieve correct future clip from candidate pool via cosine similarity
3. Procedural Plausibility — classify real vs violated 3-clip sequences

Pipeline: 5-sec clips @ 64 frames → frozen V-JEPA 2 ViT-L → 1024-dim embeddings → sklearn probes
Deadline: ACS Clinical Congress abstract, March 2, 2026, 1:00 PM CT

When the user asks to change something in the code, explain concisely what the change would be and confirm you will implement it. Keep responses concise and actionable."""


def _post_to_discord(content: str, username: str = "JARVIS Dashboard"):
    """Post a message to Discord via webhook."""
    if not DISCORD_WEBHOOK_URL:
        return False
    import urllib.request
    data = json.dumps({"username": username, "content": content}).encode()
    req = urllib.request.Request(DISCORD_WEBHOOK_URL, data=data, headers={
        "Content-Type": "application/json",
        "User-Agent": "JARVIS-Dashboard/1.0"
    })
    try:
        urllib.request.urlopen(req, timeout=8)
        return True
    except Exception as e:
        print(f"Webhook error: {e}")
        return False


@app.post("/api/ask-jarvis")
async def ask_jarvis(payload: dict):
    """
    Ask JARVIS a question from the dashboard.
    Flow: post question → call OpenClaw gateway → get response → post both to Discord.
    """
    selected_text = payload.get("selected_text", "")
    question = payload.get("question", "")
    context_hint = payload.get("context_hint", "")

    if not question:
        return {"status": "error", "message": "No question provided"}

    # Build user message with context
    user_msg = question
    if selected_text:
        user_msg = f"[Dashboard context] Selected text: \"{selected_text[:400]}\"\n\n{question}"
    if context_hint:
        user_msg += f"\n\n(Active step: {context_hint})"

    # 1. Post question to Discord immediately
    q_discord = f"**[Dashboard → JARVIS]** {question}"
    if selected_text:
        q_discord += f"\n> 📌 *Context:* `{selected_text[:200]}`"
    _post_to_discord(q_discord)

    # 2. Call OpenClaw gateway for response
    import urllib.request as ureq
    import urllib.error
    gw_payload = {
        "model": "anthropic/claude-sonnet-4-6",
        "messages": [
            {"role": "system", "content": JARVIS_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg}
        ],
        "max_tokens": 600,
        "stream": False
    }
    gw_data = json.dumps(gw_payload).encode()
    gw_req = ureq.Request(GATEWAY_URL, data=gw_data, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GATEWAY_TOKEN}",
        "User-Agent": "JARVIS-Dashboard/1.0"
    })

    try:
        with ureq.urlopen(gw_req, timeout=30) as resp:
            gw_resp = json.loads(resp.read())
        jarvis_reply = gw_resp["choices"][0]["message"]["content"]
    except Exception as e:
        jarvis_reply = f"_(gateway error: {e})_"

    # 3. Post JARVIS response to Discord
    reply_discord = f"**[JARVIS]** {jarvis_reply}"
    _post_to_discord(reply_discord, username="JARVIS")

    return {"status": "sent", "reply": jarvis_reply}


@app.get("/api/mechanics")
async def get_mechanics():
    """Return real-time mechanical state: running commands, clip stats, disk usage."""
    mechanics = {
        "running_steps": {},
        "embedding_stats": {},
        "pipeline_config": {
            "model": "facebook/vjepa2-vitl-fpc64-256",
            "architecture": "ViT-L (Vision Transformer Large)",
            "input": "64 frames per clip → (B, 64, 3, 256, 256) after processor",
            "raw_output": "(B, 8192, 1024) — 32 temporal × 256 spatial tokens × 1024 hidden dim",
            "pooling": "Global average pool over 8192 tokens → (B, 1024)",
            "final_embedding": "1024-dim float32 vector per clip",
            "frozen": True,
            "trainable_params": 0,
        },
        "data_pipeline": {
            "clip_length_sec": 5,
            "clip_stride_sec": 2,
            "frames_per_clip": 64,
            "effective_fps": 12.8,
            "source_fps": 25,
            "frame_sampling": "uniform linspace over clip window",
            "frame_format": "(H=480, W=854, C=3) BGR → RGB → (T, C, H, W) uint8",
            "processor_output": "(T=64, C=3, H=256, W=256) float32 normalized",
            "phase_label": "majority vote over all 25fps frames in clip window",
        },
    }

    # Running process details
    for step_id, proc in running_processes.items():
        mechanics["running_steps"][step_id] = {
            "pid": proc.pid,
            "returncode": proc.returncode,
            "cmd": getattr(proc, "args", []),
        }

    # Embedding stats if available
    for vid_dir in [STUDY_DIR / "embeddings", STUDY_DIR.parent / "cholec80_study_test" / "embeddings"]:
        if vid_dir.exists():
            npy_files = list(vid_dir.glob("*.npy"))
            if npy_files:
                import numpy as np_local
                sample = np_local.load(npy_files[0])
                mechanics["embedding_stats"] = {
                    "directory": str(vid_dir),
                    "files_present": len(npy_files),
                    "sample_shape": list(sample.shape),
                    "sample_dtype": str(sample.dtype),
                    "sample_norm_mean": float(np_local.linalg.norm(sample, axis=1).mean()),
                    "sample_norm_std": float(np_local.linalg.norm(sample, axis=1).std()),
                    "sample_cosine_clip0_clip1": float(
                        np_local.dot(sample[0], sample[1]) /
                        (np_local.linalg.norm(sample[0]) * np_local.linalg.norm(sample[1]))
                    ) if len(sample) > 1 else None,
                }
                break

    return mechanics


@app.get("/api/architecture")
async def get_architecture():
    """
    Self-documentation of this module's full architecture.
    This is the JarvisOS Module Manifest — every module exposes this endpoint
    so JarvisOS can discover and display its own internals.
    Returns: routes, WebSocket protocol, data schemas, file locations, design patterns.
    """
    from fastapi.routing import APIRoute

    # ── Live route introspection ──────────────────────────────────────────────
    routes = []
    for route in app.routes:
        if isinstance(route, APIRoute):
            routes.append({
                "method": sorted(route.methods)[0] if route.methods else "GET",
                "path": route.path,
                "name": route.name,
                "description": (route.endpoint.__doc__ or "").strip().split("\n")[0],
            })

    # ── WebSocket protocol definition ─────────────────────────────────────────
    websocket_protocol = {
        "endpoint": "ws://localhost:8765/ws/logs",
        "direction": "server → client (broadcast only; client sends keep-alive pings)",
        "message_types": [
            {
                "type": "step_start",
                "fields": {"type": "str", "step": "str", "ts": "ISO timestamp"},
                "description": "Fired when a subprocess begins. UI moves that step to 'running' state.",
                "example": {"type": "step_start", "step": "embed", "ts": "2026-02-27T02:14:00"}
            },
            {
                "type": "log",
                "fields": {"type": "str", "step": "str", "line": "str"},
                "description": "One line of stdout from a running process. Appended to the log pane.",
                "example": {"type": "log", "step": "embed", "line": "video01 | clip 003 | Calot | emb_norm=55.43"}
            },
            {
                "type": "step_done",
                "fields": {"type": "str", "step": "str", "exit_code": "int", "ts": "ISO timestamp"},
                "description": "Fired when a subprocess exits. exit_code=0 means success. UI loads results.",
                "example": {"type": "step_done", "step": "embed", "exit_code": 0, "ts": "2026-02-27T04:20:00"}
            }
        ]
    }

    # ── Data schemas ──────────────────────────────────────────────────────────
    data_schemas = {
        "embedding_file": {
            "path": "/mnt/g/Research/cholec80_study/embeddings/video{N:02d}.npy",
            "type": "numpy float32",
            "shape": "(N_clips, 1024)",
            "description": "One file per video. Each row is the mean-pooled V-JEPA 2 embedding for one 5-sec clip.",
            "example": "video01.npy shape (47, 1024) — 47 clips from a 96-sec video"
        },
        "clip_metadata": {
            "path": "/mnt/g/Research/cholec80_study/all_clips_meta.json",
            "type": "JSON list",
            "fields": {
                "video_id": "int 1-80",
                "clip_idx": "int within video",
                "start_sec": "float",
                "end_sec": "float",
                "phase": "int 0-6",
                "phase_name": "str (Preparation, CalotTriangleDissection, etc.)",
                "split": "str (train=videos 1-40, test=videos 41-80)"
            }
        },
        "probe_result": {
            "path": "results/aim{N}_{name}/{aim}_results.json",
            "type": "JSON dict keyed by delta (int)",
            "fields": {
                "accuracy": "float 0-1",
                "auroc": "float 0-1",
                "auprc": "float 0-1 (Aim 3 only)",
                "top1": "float 0-1 (Aim 2 only)",
                "mrr": "float 0-1 (Aim 2 only)",
                "n_pairs": "int"
            }
        }
    }

    # ── Phase label map ───────────────────────────────────────────────────────
    phase_map = {
        0: "Preparation",
        1: "CalotTriangleDissection",
        2: "ClippingCutting",
        3: "GallbladderDissection",
        4: "GallbladderPackaging",
        5: "CleaningCoagulation",
        6: "GallbladderRetraction"
    }

    # ── Design patterns (JarvisOS template) ──────────────────────────────────
    design_patterns = {
        "module_pattern": "JarvisOS Module v1",
        "steps": [
            {
                "name": "Configuration block",
                "file": "server.py:1-50",
                "description": "All paths, env vars, external URLs at the top. No magic strings elsewhere."
            },
            {
                "name": "stream_process()",
                "file": "server.py:stream_process",
                "description": "Universal pattern: any script can be run + logged. Takes (step_id, cmd[]). WS broadcasts step_start → log lines → step_done. Discord-alerts on GPU steps."
            },
            {
                "name": "POST /api/run/<step>",
                "file": "server.py:run_*",
                "description": "Each run endpoint builds the CLI command and calls asyncio.create_task(stream_process(...)). Non-blocking — returns immediately."
            },
            {
                "name": "GET /api/architecture",
                "file": "server.py:get_architecture",
                "description": "Module Manifest. JarvisOS shell calls this on mount to build the sidebar, help tooltips, and documentation view. Every module must implement this."
            },
            {
                "name": "GET /api/status",
                "file": "server.py:get_status",
                "description": "Live health check. GPU stats, disk, file existence flags, running processes. Called every 15 seconds by the UI."
            }
        ],
        "how_to_add_new_step": {
            "backend": [
                "1. Add @app.post('/api/run/your-step') with a function that calls stream_process()",
                "2. Add @app.post('/api/stop/your-step') — or use the generic /api/stop/<id>",
                "3. If it produces results, add GET /api/results/your-step"
            ],
            "frontend": [
                "1. Add a step-item div in the .sidebar nav",
                "2. Add a view div with id='v-your-step' in #views",
                "3. Call go('your-step') in the nav item's onclick",
                "4. Add your-step to the stepMap dict in JS"
            ]
        }
    }

    # ── Key file locations ────────────────────────────────────────────────────
    key_files = {
        "server": str(Path(__file__).resolve()),
        "frontend": str(Path(__file__).parent / "index.html"),
        "scripts": str(SCRIPTS_DIR),
        "study_output": str(STUDY_DIR),
        "results": str(RESULTS_DIR),
        "cholec80_videos": str(VIDEO_DIR),
        "cholec80_annotations": str(ANNOT_DIR),
        "vjepa2_cache": "~/.cache/huggingface/hub/models--facebook--vjepa2-vitl-fpc64-256",
        "env_file": str(BASE_DIR / ".env"),
        "memory_file": "~/clawd/memory/2026-02-26.md",
        "notion_page": "313cf14c-d391-814a-838d-f809b9855a98"
    }

    return {
        "module": {
            "name": "vjepa2-surgical",
            "title": "V-JEPA 2 Surgical Study",
            "version": "2.0",
            "host": "localhost:8765",
            "pattern": "JarvisOS Module v1",
            "description": "Zero-shot surgical video understanding. Frozen V-JEPA 2 ViT-L encoder probed on Cholec80 laparoscopic video. ACS abstract deadline: March 2, 2026.",
            "model": "facebook/vjepa2-vitl-fpc64-256",
        },
        "routes": routes,
        "websocket": websocket_protocol,
        "data_schemas": data_schemas,
        "phase_label_map": phase_map,
        "design_patterns": design_patterns,
        "key_files": key_files,
        "external_services": {
            "discord_webhook": bool(DISCORD_WEBHOOK_URL),
            "openclaw_gateway": GATEWAY_URL,
            "gpu": "NVIDIA RTX 3080 Ti (12GB VRAM)",
            "cholec80_split": "videos 1-40 train / 41-80 test (Twinanda et al. 2017)"
        }
    }


@app.get("/api/files")
async def get_files():
    """
    Live file tree for this project.
    Returns sizes and modification times so the UI can show what's been built.
    """
    def file_info(p: Path) -> dict:
        try:
            stat = p.stat()
            return {
                "name": p.name,
                "size_kb": round(stat.st_size / 1024, 1),
                "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%m/%d %H:%M"),
                "is_dir": p.is_dir()
            }
        except Exception:
            return {"name": p.name, "size_kb": 0, "modified": "?", "is_dir": p.is_dir()}

    def list_dir(path: Path, depth: int = 2) -> list:
        if not path.exists() or depth == 0:
            return []
        try:
            items = []
            for p in sorted(path.iterdir()):
                info = file_info(p)
                if p.is_dir() and depth > 1:
                    info["children"] = list_dir(p, depth - 1)
                items.append(info)
            return items
        except PermissionError:
            return []

    # Study output (G drive — may be large, just show top level + embeddings count)
    embed_dir = STUDY_DIR / "embeddings"
    n_embeddings = len(list(embed_dir.glob("*.npy"))) if embed_dir.exists() else 0
    embed_size_mb = sum(f.stat().st_size for f in embed_dir.glob("*.npy")) / 1e6 if embed_dir.exists() else 0

    return {
        "project": list_dir(BASE_DIR, depth=3),
        "study_output": {
            "path": str(STUDY_DIR),
            "exists": STUDY_DIR.exists(),
            "embeddings": {"count": n_embeddings, "size_mb": round(embed_size_mb, 1)},
            "top_level": list_dir(STUDY_DIR, depth=1) if STUDY_DIR.exists() else []
        },
        "results": list_dir(RESULTS_DIR, depth=2) if RESULTS_DIR.exists() else []
    }


@app.post("/api/ask-jarvis-debug")
async def ask_jarvis_debug(payload: dict):
    """Same as ask-jarvis but returns full request/response payloads for transparency."""
    question = payload.get("question", "")
    selected_text = payload.get("selected_text", "")

    user_msg = question
    if selected_text:
        user_msg = f"[Dashboard context] Selected text: \"{selected_text[:400]}\"\n\n{question}"

    gw_payload = {
        "model": "anthropic/claude-sonnet-4-6",
        "messages": [
            {"role": "system", "content": JARVIS_SYSTEM_PROMPT[:200] + "..."},
            {"role": "user", "content": user_msg}
        ],
        "max_tokens": 600,
        "stream": False
    }

    import urllib.request as ureq
    gw_data = json.dumps({**gw_payload, "messages": [
        {"role": "system", "content": JARVIS_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg}
    ]}).encode()
    gw_req = ureq.Request(GATEWAY_URL, data=gw_data, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GATEWAY_TOKEN}",
        "User-Agent": "JARVIS-Dashboard/1.0"
    })

    try:
        with ureq.urlopen(gw_req, timeout=30) as resp:
            gw_resp = json.loads(resp.read())
        reply = gw_resp["choices"][0]["message"]["content"]
        usage = gw_resp.get("usage", {})
    except Exception as e:
        return {"status": "error", "error": str(e), "gateway_payload": gw_payload}

    _post_to_discord(f"**[Dashboard → JARVIS]** {question}", username="JARVIS Dashboard")
    _post_to_discord(f"**[JARVIS]** {reply}", username="JARVIS")

    return {
        "status": "sent",
        "reply": reply,
        "debug": {
            "gateway_url": GATEWAY_URL,
            "model_used": "anthropic/claude-sonnet-4-6",
            "tokens_used": usage,
            "user_message_sent": user_msg[:300],
            "system_prompt_length": len(JARVIS_SYSTEM_PROMPT),
            "discord_webhook_active": bool(DISCORD_WEBHOOK_URL),
            "response_length_chars": len(reply),
        }
    }


@app.websocket("/ws/logs")
async def websocket_logs(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()  # keep alive
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  V-JEPA 2 Study Dashboard")
    print("  http://localhost:8765")
    print("=" * 55)
    uvicorn.run(app, host="0.0.0.0", port=8765, log_level="warning")
