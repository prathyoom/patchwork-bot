"""Serve a local progress dashboard for an MCTS elite screen."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Patchwork MCTS</title><style>
:root{color-scheme:dark;font-family:Inter,system-ui,sans-serif}body{margin:0;background:#111827;color:#f9fafb;min-height:100vh;display:grid;place-items:center}main{width:min(980px,calc(100vw - 36px));background:#1f2937;border:1px solid #4b5563;border-radius:20px;padding:26px;box-shadow:0 25px 70px #0008}h1{margin:0}.sub{color:#9ca3af;margin:6px 0 24px}.pct{font-size:72px;font-weight:850;color:#fbbf24}.track{height:20px;background:#0f172a;border-radius:20px;overflow:hidden}.bar{height:100%;width:0;background:linear-gradient(90deg,#22d3ee,#34d399,#fbbf24);transition:.4s}.meta,.details{display:flex;gap:18px;justify-content:space-between;color:#cbd5e1;margin:10px 0}.details{font-size:14px;flex-wrap:wrap;margin-bottom:24px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:11px;border-bottom:1px solid #374151}th{color:#9ca3af}tr:first-child td{color:#6ee7b7;font-weight:700}footer{color:#9ca3af;margin-top:20px}.error{color:#fb7185}@media(max-width:700px){.pct{font-size:52px}th:nth-child(5),td:nth-child(5),th:nth-child(6),td:nth-child(6){display:none}}
</style></head><body><main><h1>Patchwork MCTS elite search</h1><div id="phase" class="sub">Starting…</div><div id="pct" class="pct">0.00%</div><div class="track"><div id="bar" class="bar"></div></div><div class="meta"><span id="games">0 / 0 games</span><span id="eta">ETA calculating…</span></div><div class="details"><span id="pairs">0 complete pairs</span><span id="rate">Throughput calculating…</span><span id="deadline">Deadline calculating…</span><span id="active">0 active jobs</span></div><table><thead><tr><th>Candidate</th><th>W-D-L</th><th>Points</th><th>Score diff</th><th>p95 decision</th><th>Pairs</th></tr></thead><tbody id="rows"></tbody></table><footer id="updated">Connecting…</footer></main><script>
const duration=s=>{if(s==null||!Number.isFinite(s))return'calculating…';s=Math.max(0,Math.round(s));const h=Math.floor(s/3600),m=Math.floor((s%3600)/60);return h?`${h}h ${m}m`:`${m}m ${s%60}s`};
async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(`HTTP ${r.status}`);const s=await r.json(),p=Number(s.percent||0);pct.textContent=`${p.toFixed(2)}%`;bar.style.width=`${Math.min(100,p)}%`;phase.textContent=`${(s.stage||'screen').replaceAll('_',' ')} · ${s.phase.replaceAll('_',' ')}`;games.textContent=`${s.completed_games} / ${s.scheduled_games} games`;eta.textContent=`ETA ${duration(s.eta_seconds)}`;pairs.textContent=`${s.complete_pairs||0} complete pairs`;rate.textContent=s.throughput_games_per_minute==null?'Throughput calculating…':`${s.throughput_games_per_minute.toFixed(2)} games/min`;deadline.textContent=`Deadline in ${duration(s.deadline_remaining_seconds)}`;active.textContent=`${(s.active_jobs||[]).length} active jobs`;rows.innerHTML=s.standings.map((x,i)=>`<tr><td>${i<2?'★ ':''}${x.candidate}</td><td>${x.wins}-${x.draws}-${x.losses}</td><td>${(100*x.points).toFixed(1)}%</td><td>${x.mean_score_difference.toFixed(2)}</td><td>${x.latency_ms?.p95==null?'—':x.latency_ms.p95.toFixed(0)+' ms'}</td><td>${x.complete_pairs}</td></tr>`).join('');const age=Math.max(0,(Date.now()-Date.parse(s.updated_at))/1000);updated.textContent=`Auto-refreshing · updated ${age.toFixed(0)}s ago · latest ${s.latest_completion||'none'}`;updated.className=age>10?'error':''}catch(e){updated.textContent=`Waiting for status: ${e.message}`;updated.className='error'}}refresh();setInterval(refresh,2000);
</script></body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            route = urlparse(self.path).path
            if route == "/":
                payload, code, content_type = PAGE.encode(), 200, "text/html; charset=utf-8"
            elif route == "/api/status":
                try:
                    payload, code = (run_dir / "status.json").read_bytes(), 200
                except OSError as error:
                    payload, code = json.dumps({"error": str(error)}).encode(), 503
                content_type = "application/json; charset=utf-8"
            else:
                payload, code, content_type = b"not found\n", 404, "text/plain; charset=utf-8"
            self.send_response(code); self.send_header("Content-Type", content_type); self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)

        def log_message(self, _format: str, *_values: object) -> None:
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
