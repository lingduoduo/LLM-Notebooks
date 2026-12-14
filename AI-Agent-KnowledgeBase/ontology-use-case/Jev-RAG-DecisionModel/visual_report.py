"""Dependency-free, offline HTML view of evaluation results and navigation traces."""
from __future__ import annotations

from html import escape
from pathlib import Path


def text(value) -> str:
    return escape(str(value), quote=True)


def labels(values) -> str:
    return ", ".join(text(v) for v in values) or "None"


def render_report(runs: list[dict], cases: list[dict]) -> str:
    gold = {c["id"]: c for c in cases}
    sections = []
    overview_rows = []
    for run_index, run in enumerate(runs):
        metrics = run["report"]["concepts"]
        rows = run.get("rows") or []
        recall = metrics.get("recall")
        # Evaluator versions may expose micro_recall rather than recall.
        recall = metrics.get("micro_recall", recall)
        recall_label = "Unavailable" if recall is None else f"{recall:.1%}"
        cost_kind = "Estimated" if run.get("cost_estimated") else "Nominal"
        run_id = f"run-{run_index}"
        kind = " (fake judge)" if run.get("judge_kind") == "fake" else ""
        recall_meter = (f'<meter min="0" max="1" value="{recall}" '
                        f'aria-label="Gold concept recall for {text(run["name"])}">'
                        f'{recall_label}</meter>' if recall is not None else "")
        counts = (f'{text(metrics["tp"])} returned / {text(metrics["fn"])} missing'
                  if "tp" in metrics and "fn" in metrics else "Counts unavailable")
        overview_rows.append(
            f'<tr><th scope="row"><a href="#{run_id}">{text(run["name"])}</a>{kind}</th>'
            f'<td>{recall_meter}<span>{recall_label}</span><small>{counts}</small></td>'
            f'<td>{metrics["micro_f1"]:.3f}</td>'
            f'<td>{text(run.get("requests", "Unavailable"))}</td>'
            f'<td>${run.get("cost_usd", 0):.6f}<small>{cost_kind}</small></td></tr>'
        )
        details = []
        for row in rows:
            case_id = row.get("case_id", "Unidentified case")
            case = gold.get(case_id)
            predicted = set(row.get("concept_ids") or [])
            expected = set(case["expected_concepts"]) if case else None
            comparison = (
                f'<p>Gold: {labels(sorted(expected))}</p>'
                f'<p class="found">Returned gold: {labels(sorted(expected & predicted))}</p>'
                f'<p class="missed">Missing gold: {labels(sorted(expected - predicted))}</p>'
                f'<p>Extra predictions: {labels(sorted(predicted - expected))}</p>'
                if expected is not None else '<p>Gold labels unavailable for this case.</p>'
            )
            stages = []
            for index, stage in enumerate(row.get("trace") or [], 1):
                if "choice" in stage:
                    content = f'Choice shortlist: {labels(stage["choice"])}'
                elif "reopened" in stage:
                    content = f'Recovery re-opened pruned branches: {labels(stage["reopened"])}'
                else:
                    content = (f'Judged: {labels(stage.get("judged", []))}<br>'
                               f'Expanded: {labels(stage.get("kept", []))}<br>'
                               f'Pruned branches: {labels(stage.get("pruned", []))}')
                stages.append(f'<li><strong>Stage {index}</strong><p>{content}</p>'
                              f'<small>{text(stage.get("requests", "Unavailable"))} requests</small></li>')
            trace = ('<ol class="stages">' + ''.join(stages) + '</ol>' if stages else
                     '<p>No navigation trace recorded.</p>')
            subject = case.get("subject", "") if case else ""
            details.append(f'<details><summary>{text(case_id)}: {text(subject)}</summary>'
                           f'<div class="case">{comparison}<p>Predictions: '
                           f'{labels(row.get("concept_ids") or [])}</p>{trace}</div></details>')
        evidence = ''.join(details) or '<p>Per-case predictions unavailable for this run.</p>'
        fake = '<p class="missed">Offline fake judge: scores do not measure model quality.</p>' if run.get("judge_kind") == "fake" else ""
        sections.append(f'''<section id="{run_id}"><h2>{text(run['name'])}</h2>{fake}
<div class="flow" aria-label="Evaluation summary">
<div>Evaluated cases<strong>{text(run['report'].get('count', 'Unavailable'))}</strong></div>
<div>Retrieval requests<strong>{text(run.get('requests', 'Unavailable'))}</strong></div>
<div>Gold concept recall<strong>{recall_label}</strong></div></div>
<p>Micro-F1: {metrics['micro_f1']:.3f}. {cost_kind} cost: ${run.get('cost_usd', 0):.6f}.</p>
{evidence}<p><a href="#comparison">Back to comparison</a></p></section>''')
    overview = ('''<div id="comparison" class="comparison" role="region" tabindex="0"
aria-label="Retrieval mode comparison, scroll horizontally on small screens">
<table><caption>Retrieval modes at a glance<small class="scroll-hint">Scroll horizontally to compare all columns.</small></caption><thead><tr>
<th scope="col">Mode</th><th scope="col">Gold concept recall</th>
<th scope="col">Micro-F1</th><th scope="col">Requests</th><th scope="col">Cost</th>
</tr></thead><tbody>''' + ''.join(overview_rows) + '</tbody></table></div>') if runs else ""
    return '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DecisionRAG evidence flow</title><style>
:root{color-scheme:light;--ink:#19394c;--blue:#d8edf8;--green:#166449;--red:#a12b35}
*{box-sizing:border-box}body{margin:0;background:#f6fafc;color:var(--ink);font:17px/1.6 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:40px 24px}h1{font:700 clamp(32px,6vw,52px)/1.1 Georgia,serif;margin:0 0 20px}
h2{font-size:22px;overflow-wrap:anywhere}header p{max-width:76ch}a{color:#15537b}
.comparison{overflow-x:auto;margin-top:30px;scroll-margin-top:20px}
table{width:100%;min-width:800px;border-collapse:collapse;background:white;font-size:15px}
caption{text-align:left;font-size:22px;font-weight:650;padding:12px 0}
th,td{text-align:left;vertical-align:top;padding:14px 12px;border-bottom:1px solid #c9dae4}
thead{background:var(--blue)}.scroll-hint{display:none;font-size:14px;font-weight:400}tbody th{min-width:240px;max-width:300px;overflow-wrap:anywhere}
td small{display:block;white-space:nowrap}meter{display:block;width:140px;height:18px;accent-color:var(--green)}
.comparison:focus-visible{outline:3px solid #176389;outline-offset:3px}
section{scroll-margin-top:20px;margin:36px 0;padding:24px;background:white;border-left:5px solid #74afce}
.flow{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;background:var(--blue);padding:12px}
.flow>div{padding:12px;border-right:2px solid white}.flow>div:last-child{border:0;color:var(--green)}
strong{font-weight:650}.flow strong{display:block;font-size:28px}.found{color:var(--green)}.missed{color:var(--red)}
details{border-top:1px solid #c9dae4}summary{cursor:pointer;padding:14px 0;overflow-wrap:anywhere}
summary:focus-visible,a:focus-visible{outline:3px solid #176389;outline-offset:3px}.case{padding:0 12px 16px;overflow-wrap:anywhere}
.stages{border-left:3px solid #74afce;padding-left:30px}.stages li{padding:8px}.stages p{margin:4px 0}
small,footer{color:#4a6271}@media(max-width:600px){.scroll-hint{display:block}main{padding:24px 12px}section{padding:16px}.flow{grid-template-columns:1fr}.flow>div{border-right:0;border-bottom:2px solid white}}
</style><main><header><h1>Where evidence gets through</h1>
<p>Compare retrieval modes from candidate screening to returned concepts. Open a case to inspect its predictions and the branches expanded or pruned.</p>
<p>Missing gold means a labeled concept was not returned. It does not prove pruning caused the miss: thresholds and scoring also affect results. Counts below are evaluation measurements, not generator performance.</p>
<p>Inspired by the capability bottleneck in <a href="https://arxiv.org/pdf/2610.35868">DecisionRAG, Figure 1</a>.</p>
</header>''' + overview + (''.join(sections) or '<p>No completed runs. Run an evaluation to populate this report.</p>') + '''
<footer>Costs include cached responses and may be estimated. Baseline request counts cover this evaluation, not offline preparation. This small synthetic benchmark does not establish general model capability.</footer></main></html>'''


def write_visual_report(runs: list[dict], cases: list[dict], path: Path) -> None:
    Path(path).write_text(render_report(runs, cases), encoding="utf-8")
