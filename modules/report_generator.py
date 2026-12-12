"""Inspection report generation (JSON + self-contained HTML)."""
from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from config import InspectionConfig
from modules.feature_extraction import AnalysisResult
from modules.scoring import QualityReport

DISCLAIMER = ("Configurable project-specific score using demonstration thresholds. It is not a validated "
              "marketplace score and does not certify compliance with any real marketplace policy.")


def image_to_data_uri(img: np.ndarray, max_side: int = 520) -> str:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("Could not encode image for the report")
    return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")


def build_report_dict(filename: str, file_info: dict, analysis: AnalysisResult, quality: QualityReport,
                      cfg: InspectionConfig, ml_prediction: dict | None = None,
                      enhancement_steps: list[str] | None = None) -> dict:
    return {
        "report_type": "E-Commerce Image Quality Inspection",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "file": {"name": filename, **file_info},
        "summary": {"status": quality.status, "overall_score": round(quality.overall_score, 1),
                    "pass_mark": cfg.pass_score, "rule_based_label": quality.rule_label,
                    "ml_label": (ml_prediction or {}).get("label")},
        "metric_scores": {k: round(v, 1) for k, v in quality.metric_scores.items()},
        "defects": [d.to_dict() for d in quality.defects],
        "reasons_for_rejection": quality.reasons,
        "recommendations": quality.recommendations,
        "ml_prediction": ml_prediction,
        "segmentation": {"method": analysis.segmentation.method, "success": analysis.segmentation.success,
                         "message": analysis.segmentation.message, "bbox_xywh": analysis.segmentation.bbox,
                         "n_regions": analysis.segmentation.n_components},
        "measurements": {k: round(v, 5) for k, v in analysis.features.items()},
        "timings_ms": {k: round(v, 1) for k, v in analysis.timings_ms.items()},
        "enhancement_steps": enhancement_steps or [],
        "configuration": cfg.to_dict(),
        "disclaimer": DISCLAIMER,
    }


def render_html_report(report: dict, images: dict[str, np.ndarray]) -> str:
    s = report["summary"]
    color = "#1a7f37" if s["status"] == "PASS" else "#cf222e"
    esc = html.escape

    def rows(d: dict) -> str:
        return "".join(f"<tr><td>{esc(str(k))}</td><td>{esc(str(v))}</td></tr>" for k, v in d.items())

    defects = "".join(
        f"<tr><td>{esc(d['severity'])}</td><td>{esc(d['category'])}</td><td>{esc(d['message'])}</td>"
        f"<td>{esc(d['recommendation'])}</td></tr>" for d in report["defects"]) or \
        "<tr><td colspan='4'>No defects detected.</td></tr>"
    gallery = "".join(f"<figure><img src='{image_to_data_uri(img)}'/><figcaption>{esc(name)}</figcaption></figure>"
                      for name, img in images.items())
    ml = report.get("ml_prediction") or {}
    ml_html = ""
    if ml:
        probs = "".join(f"<tr><td>{esc(k)}</td><td>{v:.1%}</td></tr>" for k, v in ml.get("probabilities", {}).items())
        ml_html = f"<h2>Machine-learning classification ({esc(ml.get('model', ''))})</h2>" \
                  f"<p>Predicted: <b>{esc(str(ml.get('label')))}</b></p><table>{probs}</table>"
    recs = "".join(f"<li>{esc(r)}</li>" for r in report["recommendations"]) or "<li>None.</li>"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Inspection report - {esc(report['file']['name'])}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:32px;color:#1f2328;max-width:1100px}}
h1{{margin-bottom:4px}} h2{{margin-top:28px;border-bottom:1px solid #d0d7de;padding-bottom:4px}}
.badge{{display:inline-block;padding:6px 14px;border-radius:6px;color:#fff;background:{color};font-weight:700}}
.score{{font-size:40px;font-weight:700;margin:8px 0}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border:1px solid #d0d7de;padding:5px 8px;text-align:left}}
th{{background:#f6f8fa}} .gallery{{display:flex;flex-wrap:wrap;gap:12px}}
figure{{margin:0;width:250px}} figure img{{width:250px;border:1px solid #d0d7de}} figcaption{{font-size:12px;color:#57606a}}
.note{{font-size:12px;color:#57606a;background:#f6f8fa;padding:8px;border-radius:6px}}
</style></head><body>
<h1>E-Commerce Image Quality Inspection</h1>
<p>{esc(report['file']['name'])} &middot; generated {esc(report['generated_at'])}</p>
<span class="badge">{esc(s['status'])}</span>
<div class="score">{s['overall_score']} / 100</div>
<p>Rule-based label: <b>{esc(s['rule_based_label'])}</b>{' &middot; ML label: <b>' + esc(str(s['ml_label'])) + '</b>' if s['ml_label'] else ''}
&middot; pass mark {s['pass_mark']}</p>
<p class="note">{esc(report['disclaimer'])}</p>
<h2>Metric scores (0-100, 50 = at threshold)</h2><table>{rows(report['metric_scores'])}</table>
<h2>Detected defects</h2><table><tr><th>Severity</th><th>Category</th><th>Finding</th><th>Recommendation</th></tr>{defects}</table>
<h2>Improvement suggestions</h2><ul>{recs}</ul>
{ml_html}
<h2>Processing stages</h2><div class="gallery">{gallery}</div>
<h2>Segmentation</h2><table>{rows(report['segmentation'])}</table>
<h2>Measurements</h2><table>{rows(report['measurements'])}</table>
<h2>File</h2><table>{rows(report['file'])}</table>
<h2>Processing time (ms)</h2><table>{rows(report['timings_ms'])}</table>
</body></html>"""


def save_report(report: dict, html_text: str, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:80] or "report"
    json_path, html_path = out_dir / f"{safe}_report.json", out_dir / f"{safe}_report.html"
    json_path.write_text(json.dumps(report, indent=2, default=str))
    html_path.write_text(html_text, encoding="utf-8")
    return json_path, html_path
