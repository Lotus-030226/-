"""Builds a generic static HTML experiment report from an MLflow store. It has no project imports.

The page is one self-contained HTML file with an ablation ladder, seed groups, a run table, and learning curves.
All labels come from the config, so a project can use any language.
"""
from __future__ import annotations

import html
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_TEXT: dict[str, str] = {
    "title": "Experiment report",
    "generated": "Generated",
    "summary": "Summary",
    "best": "Best version",
    "baseline": "Baseline",
    "gain": "Gain over baseline",
    "noise": "Noise threshold",
    "ladder": "Ablation ladder",
    "step": "Step",
    "value": "Value",
    "delta": "Change",
    "significant": "Beyond noise",
    "yes": "yes",
    "no": "no",
    "groups": "Seed groups (mean ± SD)",
    "group": "Group",
    "n": "Seeds",
    "mean": "Mean",
    "sd": "SD",
    "curves": "Learning curves",
    "runs": "All runs",
    "run": "Run",
    "device": "Device",
    "time": "Training time (min)",
    "memory": "Peak memory (MB)",
    "gpu": "Mean GPU use (%)",
    "legend": "Bold = best, underline = second best. Change is against the previous step.",
    "empty": "No data",
}
PALETTE = ("#4F6D8F", "#B5694F", "#4E8A6E", "#8A6399", "#C29B38", "#3B8EA5", "#7A7A7A")


def _fmt(value: float | None, digits: int = 4) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _client(local_root: Path | str | None):
    from mlflow.tracking import MlflowClient

    from .store import local_store_paths, sqlite_uri_for_path

    db, _ = local_store_paths(local_root)
    return MlflowClient(tracking_uri=sqlite_uri_for_path(db))


def collect_runs(client: Any, experiments: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Returns finished runs keyed by run name (newest run wins when names repeat)."""
    ids = [e.experiment_id for e in client.search_experiments() if not experiments or e.name in experiments]
    runs = client.search_runs(ids, filter_string="attributes.status = 'FINISHED'", order_by=["attributes.start_time ASC"], max_results=2000)
    out: dict[str, dict[str, Any]] = {}
    for r in runs:
        name = r.data.tags.get("mlflow.runName", r.info.run_id[:8])
        out[name] = {"id": r.info.run_id, "tags": dict(r.data.tags), "params": dict(r.data.params), "metrics": dict(r.data.metrics)}
    return out


def _mean_history(client: Any, run_id: str, key: str) -> float | None:
    values = [m.value for m in client.get_metric_history(run_id, key)]
    return statistics.fmean(values) if values else None


def ladder_rows(runs: Mapping[str, Any], ladder: Sequence[Mapping[str, str]], metric: str, noise: float, higher_is_better: bool = True, step_tag: str = "ablation_step") -> list[dict[str, Any]]:
    """Builds ladder rows with change against the previous step and a beyond-noise flag."""
    rows: list[dict[str, Any]] = []
    prev: float | None = None
    for item in ladder:
        run = runs.get(item["run"])
        value = run["metrics"].get(metric) if run else None
        step = item.get("label") or (run["tags"].get(step_tag) if run else None) or item["run"]
        delta = None if (value is None or prev is None) else value - prev
        gain = delta if (delta is None or higher_is_better) else -delta
        rows.append({"id": item.get("id", ""), "step": step, "value": value, "delta": delta, "beyond": None if gain is None else gain > noise})
        if value is not None:
            prev = value
    return rows


def rank_marks(values: Sequence[float | None], higher_is_better: bool = True) -> tuple[int | None, int | None]:
    """Returns the index of the best and second best value."""
    idx = [i for i, v in enumerate(values) if v is not None]
    idx.sort(key=lambda i: values[i], reverse=higher_is_better)  # type: ignore[arg-type,return-value]
    return (idx[0] if idx else None, idx[1] if len(idx) > 1 else None)


def group_stats(runs: Mapping[str, Any], names: Sequence[str], metric: str) -> dict[str, Any]:
    vals = [runs[n]["metrics"][metric] for n in names if n in runs and metric in runs[n]["metrics"]]
    return {"n": len(vals), "mean": statistics.fmean(vals) if vals else None, "sd": statistics.stdev(vals) if len(vals) > 1 else None}


def _svg_curves(series: Mapping[str, Sequence[float]], width: int = 720, height: int = 300) -> str:
    if not series:
        return ""
    lo = min(min(v) for v in series.values()); hi = max(max(v) for v in series.values())
    n = max(len(v) for v in series.values()); pad = 40
    if hi == lo:
        hi = lo + 1e-6
    def xy(i: int, v: float) -> str:
        return f"{pad + (width - pad - 10) * i / max(n - 1, 1):.1f},{height - pad - (height - pad - 10) * (v - lo) / (hi - lo):.1f}"
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" style="max-width:100%;height:auto">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4; y = height - pad - (height - pad - 10) * k / 4
        parts.append(f'<line x1="{pad}" x2="{width-10}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e4e4e4"/><text x="4" y="{y+4:.1f}" font-size="11" fill="#666">{v:.3f}</text>')
    for j, (name, vals) in enumerate(series.items()):
        color = PALETTE[j % len(PALETTE)]
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{" ".join(xy(i, v) for i, v in enumerate(vals))}"/>')
        parts.append(f'<text x="{pad + 8}" y="{18 + 15 * j}" font-size="12" fill="{color}">{html.escape(name)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _cell(text: str, best: bool, second: bool) -> str:
    if best:
        text = f"<b>{text}</b>"
    elif second:
        text = f"<u>{text}</u>"
    return f"<td class=num>{text}</td>"


def build_report(config: Mapping[str, Any], local_root: Path | str | None = None) -> str:
    """Returns the report HTML for a report config."""
    import time

    t = {**DEFAULT_TEXT, **dict(config.get("text", {}))}
    labels = dict(config.get("labels", {}))
    metric = config["primary_metric"]
    mlabel = labels.get(metric, metric)
    noise = float(config.get("noise", 0.0))
    hib = bool(config.get("higher_is_better", True))
    client = _client(local_root)
    runs = collect_runs(client, config.get("experiments", []))
    esc = html.escape
    body: list[str] = []

    rows = ladder_rows(runs, config.get("ladder", []), metric, noise, hib, config.get("step_tag", "ablation_step"))
    vals = [r["value"] for r in rows]
    best_i, second_i = rank_marks(vals, hib)
    if rows and rows[0]["value"] is not None and best_i is not None:
        base = rows[0]["value"]; top = rows[best_i]
        body.append(f"<h2>{esc(t['summary'])}</h2><ul><li>{esc(t['baseline'])}：{_fmt(base)}（{esc(mlabel)}）</li>"
                    f"<li>{esc(t['best'])}：{esc(str(top['step']))} = {_fmt(top['value'])}</li>"
                    f"<li>{esc(t['gain'])}：{_fmt(top['value'] - base)}</li><li>{esc(t['noise'])}：{noise:g}</li></ul>")
    if rows:
        body.append(f"<h2>{esc(t['ladder'])}</h2><p class=note>{esc(t['legend'])}</p><table><tr><th>#</th><th>{esc(t['step'])}</th><th>{esc(mlabel)}</th><th>{esc(t['delta'])}</th><th>{esc(t['significant'])}</th></tr>")
        for i, r in enumerate(rows):
            flag = "–" if r["beyond"] is None else (t["yes"] if r["beyond"] else t["no"])
            d = "–" if r["delta"] is None else f"{r['delta']:+.4f}"
            body.append(f"<tr><td>{esc(str(r['id']))}</td><td>{esc(str(r['step']))}</td>{_cell(_fmt(r['value']), i == best_i, i == second_i)}<td class=num>{d}</td><td>{esc(flag)}</td></tr>")
        body.append("</table>")

    groups = config.get("groups", [])
    if groups:
        stats = [group_stats(runs, g["runs"], metric) for g in groups]
        b, s2 = rank_marks([x["mean"] for x in stats], hib)
        body.append(f"<h2>{esc(t['groups'])}</h2><table><tr><th>{esc(t['group'])}</th><th>{esc(t['n'])}</th><th>{esc(t['mean'])}</th><th>{esc(t['sd'])}</th></tr>")
        for i, (g, st) in enumerate(zip(groups, stats)):
            body.append(f"<tr><td>{esc(g['label'])}</td><td class=num>{st['n']}</td>{_cell(_fmt(st['mean']), i == b, i == s2)}<td class=num>{_fmt(st['sd'])}</td></tr>")
        body.append("</table>")

    curve_key = config.get("curve_metric")
    curve_runs = config.get("curve_runs", [])
    if curve_key and curve_runs:
        series = {}
        for name in curve_runs:
            if name in runs:
                series[name] = [m.value for m in sorted(client.get_metric_history(runs[name]["id"], curve_key), key=lambda m: m.step)]
        body.append(f"<h2>{esc(t['curves'])}（{esc(labels.get(curve_key, curve_key))}）</h2>{_svg_curves({k: v for k, v in series.items() if v})}")

    show = config.get("run_table") or [r["run"] for r in config.get("ladder", [])] or list(runs)
    body.append(f"<h2>{esc(t['runs'])}</h2><table><tr><th>{esc(t['run'])}</th><th>{esc(mlabel)}</th><th>{esc(t['device'])}</th><th>{esc(t['time'])}</th><th>{esc(t['memory'])}</th><th>{esc(t['gpu'])}</th></tr>")
    for name in show:
        r = runs.get(name)
        if not r:
            continue
        m = r["metrics"]
        total = m.get("time/total_seconds")
        gpu = _mean_history(client, r["id"], "system/gpu_0_utilization_percentage")
        body.append(f"<tr><td>{esc(name)}</td><td class=num>{_fmt(m.get(metric))}</td><td>{esc(r['tags'].get('env.device', ''))}</td>"
                    f"<td class=num>{_fmt(total / 60 if total else None, 1)}</td><td class=num>{_fmt(m.get('memory/peak_mb'), 0)}</td><td class=num>{_fmt(gpu, 0)}</td></tr>")
    body.append("</table>")

    css = ("body{font:15px/1.6 -apple-system,'PingFang TC','Noto Sans TC',sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#222}"
           "table{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}th,td{border-bottom:1px solid #ddd;padding:.35rem .6rem;text-align:left}"
           "th{background:#f6f6f6}td.num{text-align:right;font-variant-numeric:tabular-nums}.note{color:#666;font-size:13px}")
    return (f"<!doctype html><html lang=\"zh-Hant\"><meta charset=\"utf-8\"><title>{esc(config.get('title', t['title']))}</title><style>{css}</style>"
            f"<h1>{esc(config.get('title', t['title']))}</h1><p class=note>{esc(t['generated'])}：{time.strftime('%Y-%m-%d %H:%M')}</p>{''.join(body)}</html>")


def write_report(config: Mapping[str, Any], out_path: Path | str, local_root: Path | str | None = None) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(config, local_root), encoding="utf-8")
    return out
