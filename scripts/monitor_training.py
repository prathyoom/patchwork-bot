"""Serve a small live dashboard for a coevolution experiment directory."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Patchwork Training Progress</title>
  <style>
    :root { color-scheme: dark; font-family: ui-rounded, system-ui, sans-serif; }
    body { margin: 0; min-height: 100vh; background: #161326; color: #fff9e9; display: grid; place-items: center; }
    main { width: min(760px, calc(100vw - 40px)); background: #24203a; border: 1px solid #514a74; border-radius: 22px; padding: 28px; box-shadow: 0 22px 80px #08071199; }
    h1 { margin: 0 0 8px; font-size: clamp(28px, 5vw, 44px); }
    .phase { color: #c9bfff; margin-bottom: 24px; }
    .percent { font-size: clamp(52px, 12vw, 96px); font-weight: 850; line-height: 1; color: #ffd166; }
    .track { height: 22px; background: #12101e; border-radius: 999px; overflow: hidden; margin: 20px 0 12px; border: 1px solid #514a74; }
    .bar { height: 100%; width: 0; background: linear-gradient(90deg, #7bdff2, #b2f7ef, #ffd166); transition: width .5s ease; }
    .games { color: #ddd7f2; font-variant-numeric: tabular-nums; }
    .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-top: 24px; }
    .card { background: #19162a; border-radius: 14px; padding: 14px 16px; }
    .label { color: #9f98bf; font-size: 13px; text-transform: uppercase; letter-spacing: .08em; }
    .value { margin-top: 6px; font-size: 21px; font-weight: 700; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
    footer { margin-top: 20px; color: #817a9f; font-size: 13px; }
    .error { color: #ff8fab; }
    @media (max-width: 560px) { .grid { grid-template-columns: 1fr; } main { padding: 20px; } }
  </style>
</head>
<body>
<main>
  <h1>Patchwork evolution</h1>
  <div id="phase" class="phase">Loading current phase…</div>
  <div id="percent" class="percent">—</div>
  <div class="track"><div id="bar" class="bar"></div></div>
  <div id="games" class="games">Reading experiment status…</div>
  <section class="grid">
    <div class="card"><div class="label">Generation</div><div id="generation" class="value">—</div></div>
    <div class="card"><div class="label">Throughput</div><div id="throughput" class="value">—</div></div>
    <div class="card"><div class="label">ETA</div><div id="eta" class="value">—</div></div>
    <div class="card"><div class="label">Workers active</div><div id="inflight" class="value">—</div></div>
    <div class="card"><div class="label">Archive panels</div><div id="archives" class="value">—</div></div>
    <div class="card"><div class="label">Last completed task</div><div id="task" class="value">—</div></div>
  </section>
  <footer id="updated">Not updated yet</footer>
</main>
<script>
const fmtDuration = seconds => {
  if (seconds == null || !Number.isFinite(seconds)) return 'Calculating…';
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${r}s` : `${r}s`;
};
async function refresh() {
  try {
    const response = await fetch('/api/status', {cache: 'no-store'});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const s = await response.json();
    const percent = Number(s.percent || 0);
    document.getElementById('phase').textContent = s.phase_label;
    document.getElementById('percent').textContent = `${percent.toFixed(2)}%`;
    document.getElementById('bar').style.width = `${Math.min(100, Math.max(0, percent))}%`;
    document.getElementById('games').textContent = s.phase === 'completed'
      ? 'All scheduled phases finished'
      : `${Number(s.completed_games || 0).toLocaleString()} / ${Number(s.scheduled_games || 0).toLocaleString()} games`;
    document.getElementById('generation').textContent = s.generation_label;
    document.getElementById('throughput').textContent = s.throughput == null ? 'Warming up…' : `${s.throughput.toFixed(2)} games/s`;
    document.getElementById('eta').textContent = fmtDuration(s.eta_seconds);
    document.getElementById('inflight').textContent = s.inflight_jobs ?? '—';
    document.getElementById('archives').textContent = s.archive_challenges;
    document.getElementById('task').textContent = s.last_task_id || '—';
    document.getElementById('updated').textContent = `Auto-refreshing every 2 seconds · Updated ${new Date(s.observed_at).toLocaleTimeString()}`;
    document.getElementById('updated').className = '';
  } catch (error) {
    document.getElementById('updated').textContent = `Could not read status: ${error.message}`;
    document.getElementById('updated').className = 'error';
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


def _status(run_dir: Path) -> dict:
    status_path = run_dir / "status.json"
    config_path = run_dir / "config.json"
    status = json.loads(status_path.read_text())
    config = json.loads(config_path.read_text())
    phase = str(status.get("phase", "unknown"))
    generation_index = None
    if "generation-" in phase:
        try:
            generation_index = int(phase.rsplit("generation-", 1)[1])
        except ValueError:
            pass
    completed = int(status.get("completed_games", 0))
    scheduled = int(status.get("scheduled_games", 0))
    percent = float(status.get("percent", 100.0 if phase == "completed" else 0.0))
    if phase.startswith("training/"):
        phase_label = "Base training"
    elif phase.startswith("archive/"):
        phase_label = "Archive challenge"
    elif phase == "validation":
        phase_label = "Finalist validation"
    elif phase == "promotion":
        phase_label = "Held-out promotion"
    elif phase == "completed":
        phase_label = "Experiment complete"
    else:
        phase_label = phase.replace("_", " ").title()
    generations = int(config.get("generations", 0))
    generation_label = (
        f"{generation_index + 1} / {generations}"
        if generation_index is not None
        else f"{len(list((run_dir / 'generations').glob('generation-*.json')))} / {generations}"
    )
    return {
        "phase": phase,
        "phase_label": phase_label,
        "percent": percent,
        "completed_games": completed,
        "scheduled_games": scheduled,
        "generation_label": generation_label,
        "throughput": status.get("throughput_games_per_s"),
        "eta_seconds": status.get("eta_seconds"),
        "inflight_jobs": status.get("inflight_jobs"),
        "last_task_id": status.get("last_task_id"),
        "archive_challenges": len(list(run_dir.glob("archive-challenge-*.json"))),
        "observed_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not (run_dir / "config.json").exists():
        raise SystemExit(f"experiment config not found: {run_dir}")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = urlparse(self.path).path
            if route == "/":
                payload = PAGE.encode()
                content_type = "text/html; charset=utf-8"
                code = 200
            elif route == "/api/status":
                try:
                    payload = json.dumps(_status(run_dir)).encode()
                    code = 200
                except (OSError, ValueError, json.JSONDecodeError) as error:
                    payload = json.dumps({"error": str(error)}).encode()
                    code = 503
                content_type = "application/json; charset=utf-8"
            else:
                payload = b"not found\n"
                content_type = "text/plain; charset=utf-8"
                code = 404
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *values: object) -> None:
            return

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard=http://{args.host}:{args.port} run={run_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
