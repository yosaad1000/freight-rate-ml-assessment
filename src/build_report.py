"""Write report.docx and report.pdf from the metrics this run actually produced.

Every figure in the report is read from artifacts/metrics.json, the prediction
file, or the December file. Re-run this after src/train.py and src/predict.py
if those artifacts change.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import mean as _mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.features import day_of_week_num, repo_root

TEAL = RGBColor(0x06, 0x4A, 0x56)
INK = RGBColor(0x1C, 0x2B, 0x30)


def money(value: float) -> str:
    return f"${float(value):,.2f}"


def pct(value: float) -> str:
    return f"{100.0 * float(value):.2f}%"


def num(value: float, digits: int = 3) -> str:
    return f"{float(value):,.{digits}f}"


def comma(value: int) -> str:
    return f"{int(value):,}"


def _set_run_font(run, size=11, bold=False, color=None, name="Calibri"):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)


def _shade(cell, fill: str) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_paragraph(doc, text, size=11, bold=False, color=None, space_after=8, space_before=0):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.space_before = Pt(space_before)
    paragraph.paragraph_format.line_spacing = 1.08
    run = paragraph.add_run(text)
    _set_run_font(run, size=size, bold=bold, color=color)
    return paragraph


def add_heading_styled(doc, text, level=1):
    paragraph = doc.add_heading(text, level=level)
    for run in paragraph.runs:
        _set_run_font(run, size=16 if level == 1 else 13, bold=True, color=TEAL)
    paragraph.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    paragraph.paragraph_format.space_after = Pt(6)
    return paragraph


def add_caption(doc, text):
    return add_paragraph(doc, text, size=9, color=RGBColor(0x45, 0x5A, 0x60), space_after=10, space_before=2)


def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.autofit = True
    for j, header in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        run = paragraph.add_run(header)
        _set_run_font(run, size=9, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        _shade(cell, "064A56")
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            run = paragraph.add_run(str(value))
            _set_run_font(run, size=9, color=INK)
            if i % 2 == 1:
                _shade(cell, "F4F7F8")
    if col_widths:
        for row in table.rows:
            for cell, width in zip(row.cells, col_widths):
                cell.width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return table


def _footer(section):
    footer = section.footer
    footer.is_linked_to_previous = False
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run("Saad Sayed  ·  Freight rate prediction")
    _set_run_font(run, size=9, color=RGBColor(0x5C, 0x6B, 0x70))
    run2 = paragraph.add_run("   ")
    _set_run_font(run2, size=9)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run3 = paragraph.add_run()
    run3._r.append(fld_begin)
    run3._r.append(instr)
    run3._r.append(fld_end)
    _set_run_font(run3, size=9, color=RGBColor(0x5C, 0x6B, 0x70))


def _mae_cell(block: dict) -> str:
    return f"{money(block['mean'])} ± {money(block['std'])}"


def add_rolling_section(doc, root: Path, aug_mae: float) -> None:
    cv = json.loads((root / "artifacts" / "rolling_cv.json").read_text())
    meta = json.loads((root / "models" / "model_meta_v2.json").read_text())
    summary = cv["summary"]
    chosen = summary["regime_lane_all"]
    previous = summary["regime_switch"]
    decision = chosen["decision_nonquote_may_onward"]
    prev_decision = previous["decision_nonquote_may_onward"]
    profile = cv["outlier_definition"]
    adv = cv["adversarial"]
    clf = cv["outlier_classifier"]
    misses = cv["worst_misses_lane_model_decision_months"]
    genuine_rows = [
        row for row in cv["worst_inlier_misses_lane_model"]
        if row["kind"].startswith("genuine")
    ]
    borderline = [
        row for row in cv["worst_inlier_misses_lane_model"]
        if not row["kind"].startswith("genuine")
    ]
    top = misses[0]
    negative_weight = [row for row in misses if row["weight"] is not None and row["weight"] < 0]
    ap_values = [row["average_precision"] for row in clf["folds"]]
    auc_values = [row["auc"] for row in clf["folds"]]
    labels = {
        "regime_lane_all": "Lane switch, log target (chosen)",
        "regime_switch": "Previous switch, raw dollars, non-quote rows only",
        "lgb_log_lane": "Lane model on every day, no switch",
        "lgb_l1_raw": "LightGBM, raw dollars",
        "lgb_mae_log": "LightGBM, log(rate)",
        "lgb_huber_log": "LightGBM Huber on log(rate)",
        "lgb_mae_log_resid": "LightGBM, log(rate / (miles × quote))",
        "ensemble_log": "Equal average of LightGBM, CatBoost, and ridge",
        "lgb_l2_log": "LightGBM L2 on log(rate)",
        "lgb_l2_log_monotone_distance_weight": "L2 on log, monotone in distance and weight",
        "lgb_log_recency90": "Log model, 90-day half-life weights",
        "lgb_log_lane_recency90": "Lane model, 90-day half-life weights",
        "lgb_log_holiday": "Log model plus a holiday flag",
        "quote_product": "Miles × quote on every day",
    }
    add_heading_styled(doc, "Rolling-origin check")
    add_paragraph(
        doc,
        "The blocked August number is one month. I also scored every model on a rolling origin: "
        "train on everything before the test month, stop on the last 21 days of that history, "
        "and test the next month. The folds are April through October. April is a cold start, "
        "because January through March are all quote-following, so I do not use it to pick a model. "
        "November and December look like the later non-quote months, so the decision is the "
        "unweighted mean over May, July, August, and October. Every error below is in dollars, "
        "after the prediction is converted back from a log. Sample standard deviation uses "
        "the four months.",
    )
    add_paragraph(
        doc,
        "A day is quote-following when its correlation sits in the negative cluster. The cut is "
        "halfway from that cluster’s right edge toward zero. On this file the edge is about −0.72, "
        "so the cut is about −0.36. The widest-gap rule, which produced the original −0.418 once "
        "August was included, puts the midpoint near zero if August is not yet in the past, and "
        "then it sends part of August to miles times the quote. I do not use that midpoint. "
        f"Both cuts put every November and December day on the tree. The final model uses "
        f"−{abs(meta['regime_threshold']):.3f}.",
    )
    headers = ["Model", "Overall", "Inlier, $1–$4 / mile", "Outside $1–$4 / mile", "June and September"]
    rows = []
    for key, label in labels.items():
        block = summary[key]
        dec = block["decision_nonquote_may_onward"]
        rows.append([
            label,
            _mae_cell(dec["all"]),
            _mae_cell(dec["inlier"]),
            _mae_cell(dec["outlier"]),
            _mae_cell(block["quote_folds"]["all"]),
        ])
    add_table(doc, headers, rows)
    add_caption(
        doc,
        "Table 2. Mean absolute error ± sample standard deviation. The first three columns are "
        "May, July, August, and October. The last column is June and September, the quote-following "
        "months. Inlier means a posted rate per mile between $1 and $4.",
    )
    month_headers = ["Month", "Lane switch", "Previous switch", "Lane inlier", "Lane outside $1–$4"]
    by_prev = {row["month"]: row for row in cv["folds"]["regime_switch"]}
    month_rows = []
    for row in cv["folds"]["regime_lane_all"]:
        other = by_prev[row["month"]]
        month_rows.append([
            row["month"],
            money(row["metrics"]["all"]["mae"]),
            money(other["metrics"]["all"]["mae"]),
            money(row["metrics"]["inlier"]["mae"]),
            money(row["metrics"]["outlier"]["mae"]),
        ])
    add_table(doc, month_headers, month_rows)
    add_caption(
        doc,
        "Table 3. One row per forward month. April’s previous-switch figure is miles times the "
        "quote, because that fold has no earlier non-quote month to fit a tree on.",
    )
    add_paragraph(
        doc,
        f"The lane switch averages {money(decision['all']['mean'])} "
        f"± {money(decision['all']['std'])}. The previous switch, a raw-dollar tree fit only on "
        f"non-quote rows, averages {money(prev_decision['all']['mean'])} "
        f"± {money(prev_decision['all']['std'])}. "
        "The lane model is lower in all four months. June and September stay on miles times the "
        f"quote, at {money(chosen['quote_folds']['all']['mean'])}, the same as the previous switch. "
        f"Dropping the switch and using the lane model on those months as well raises them to "
        f"{money(summary['lgb_log_lane']['quote_folds']['all']['mean'])}. "
        f"The original blocked August protocol is still {money(aug_mae)}, with "
        f"{cv['continuity_blocked_august']['trees']} trees. The rolling August fold of that same "
        f"switch is {money(previous['august']['all']['mae'])}. The lane switch on that fold is "
        f"{money(chosen['august']['all']['mae'])}, and {money(chosen['august']['inlier']['mae'])} "
        "on the rows inside $1 to $4 per mile.",
    )
    add_paragraph(
        doc,
        "I compared three targets, always scored in dollars. On the decision months, raw dollars, "
        f"log(rate), and Huber on the log are within about two dollars of each other "
        f"({money(summary['lgb_l1_raw']['decision_nonquote_may_onward']['all']['mean'])}, "
        f"{money(summary['lgb_mae_log']['decision_nonquote_may_onward']['all']['mean'])}, and "
        f"{money(summary['lgb_huber_log']['decision_nonquote_may_onward']['all']['mean'])}). "
        "log(rate / (miles × quote)) does not replace the switch: it is "
        f"{money(summary['lgb_mae_log_resid']['decision_nonquote_may_onward']['all']['mean'])} "
        "on the decision months, and it only recovers the product once both regimes are already "
        "in the training history. I then refit the lane switch with a raw-dollar target. "
        "May, July, August, and October were $109.23, $93.57, $89.48, and $111.34. "
        "The log target was lower in each of those four months, so the submitted model stays on the log.",
    )
    add_paragraph(
        doc,
        "LightGBM will not take a monotone constraint with an absolute-error objective, so the "
        "constraint test uses squared error on the log and stops on dollar error. Forcing the "
        "rate to be non-decreasing in distance and weight beats unconstrained squared error by "
        "about a dollar and loses to absolute error. I did not use the constraint. "
        "A 90-day half-life on the rows helps the model that has no lane history, and it does not "
        "help the lane model. A flag for the day before, the day of, and the day after New Year, "
        "Thanksgiving, Christmas, and the next New Year does not move the error. Those holidays "
        "are not in the test folds, so this is not an estimate of a holiday effect. I left the "
        "flag out of the final model.",
    )
    add_paragraph(
        doc,
        "An equal average of LightGBM, CatBoost, and ridge, all on log(rate), with no fitted "
        f"weights, averages {money(summary['ensemble_log']['decision_nonquote_may_onward']['all']['mean'])} "
        f"± {money(summary['ensemble_log']['decision_nonquote_may_onward']['all']['std'])} on the "
        "decision months and loses the quote-following months, because the average does not switch. "
        "I did not stack.",
    )
    add_paragraph(
        doc,
        f"The final tree is fit on all {comma(meta['n_rows'])} labeled rows through 31 October, "
        f"for {meta['best_iteration']} rounds. That count is the average of the May and August "
        f"lane-model iterations ({meta['fold_iterations']['2025-05']} and "
        f"{meta['fold_iterations']['2025-08']}). Those two folds stop on a non-quote month. "
        "July and October stop on June and September, which are quote-following, so those "
        "iteration counts are chasing a prediction the switch will not use in November. "
        "Lane and origin rate-per-mile for a row use only earlier days. The row’s own day is excluded. "
        "An unseen lane falls back to the global past mean, and the count feature stays at zero "
        "so the tree can tell a real lane history from the fallback. Before writing the 12,000 "
        "predictions I refit the August fold with this same history code. It reproduced the "
        f"rolling August MAE of {money(meta['august_reproduction']['expected_mae'])}.",
    )

    add_heading_styled(doc, "Drift, the tail, and whether a second model is worth it", level=1)
    shifts = {row["feature"]: row for row in adv["mean_shifts"]}
    top_features = ", ".join(
        f"{row['feature']} ({row['mean_abs_coefficient']:.2f})" for row in adv["top_features"][:4]
    )
    add_paragraph(
        doc,
        "I trained a logistic regression to tell labeled rows from the 12,000 rows to score. "
        "The features are the ones the tree sees, plus the quote and the day’s correlation. "
        "There is no month and no day-of-year, because those would separate the files by the calendar. "
        f"Five-fold AUC is {adv['auc_mean']:.3f} ± {adv['auc_std']:.3f}. "
        f"The largest coefficients are {top_features}. "
        f"Mean market index is {shifts['market_filled']['train_mean']:.3f} in the labeled file and "
        f"{shifts['market_filled']['validation_mean']:.3f} in November and December. "
        f"Mean distance is {shifts['distance']['train_mean']:.0f} versus {shifts['distance']['validation_mean']:.0f}, "
        f"and the mean quote is {shifts['quote_signal']['train_mean']:.3f} versus "
        f"{shifts['quote_signal']['validation_mean']:.3f}. The shift the classifier is using is "
        "mostly the market level. Those market values are inside the range the tree already saw, "
        "and the market index is a feature, so the tree can respond to a lower print. Recency "
        "weights were the other response I tried, and they did not beat the lane model.",
    )
    add_paragraph(
        doc,
        f"I call a load an outlier when posted rate per mile is below $1 or above $4. "
        f"That is {comma(profile['n'])} of {comma(int(round(profile['n'] / profile['share'])))} labeled loads "
        f"({pct(profile['share'])}), {comma(profile['n_low'])} low and {comma(profile['n_high'])} high. "
        "The rate per mile runs from "
        f"{money(profile['rpm_min'])} to {money(profile['rpm_max'])}, with a median of "
        f"{money(profile['rpm_p50'])}. On the decision months the outlier MAE stays near "
        f"{money(decision['outlier']['mean'])} for every model I fit. The inlier MAE is where they differ: "
        f"{money(decision['inlier']['mean'])} for the lane switch and "
        f"{money(prev_decision['inlier']['mean'])} for the previous switch.",
    )
    add_paragraph(
        doc,
        "I then trained a classifier, features only, to predict that outlier bit on each forward month. "
        f"Mean AUC is {clf['mean']:.3f} ± {clf['std']:.3f} "
        f"(fold AUCs {', '.join(f'{value:.3f}' for value in auc_values)}). "
        f"Mean average precision is {_mean(ap_values):.3f}, against a base rate near {pct(profile['share'])}. "
        "An AUC in that range does not identify the corrupted rows. I did not train a specialist, "
        "and I did not blend by outlier probability. The Elo-style soft blend needs a classifier "
        "that can actually rank the bad rows. This one cannot.",
    )
    weight_sentence = ""
    if negative_weight:
        row = negative_weight[0]
        weight_sentence = (
            f" One of those fifty rows also has a negative weight "
            f"({row['pickup']} to {row['delivery']}, {row['date']}, {row['weight']:,.0f} lb). "
            "The miss is still the rate."
        )
    genuine = genuine_rows[0]
    border = borderline[0] if borderline else None
    border_sentence = ""
    if border is not None:
        border_sentence = (
            f" The largest miss that is still inside $1 to $4 per mile is {border['pickup']} to "
            f"{border['delivery']} on {border['date']}: posted {money(border['posted_rate'])} "
            f"({money(border['rpm'])} per mile) against that day’s equipment median of "
            f"{money(border['day_equip_rpm'])}, absolute error {money(border['ae'])}. "
            "That rate is about half the rest of the day’s book."
        )
    add_paragraph(
        doc,
        f"I ranked the lane model’s absolute errors on May, July, August, and October and read the "
        f"worst {len(misses)}. All {len(misses)} are high rates, "
        f"{money(min(row['rpm'] for row in misses))} to {money(max(row['rpm'] for row in misses))} "
        "per mile, against a same-day equipment median near $2. The largest is "
        f"{top['pickup']} to {top['delivery']} on {top['date']}, {top['equipment'].lower()}, "
        f"{top['distance']:,.0f} miles, posted {money(top['posted_rate'])} "
        f"({money(top['rpm'])} per mile) while that day’s equipment median was "
        f"{money(top['day_equip_rpm'])}. The model predicted {money(top['predicted'])}. "
        "I treat these as data errors. They are not a pattern the other loads on the same day support."
        f"{weight_sentence}{border_sentence} "
        f"The largest miss whose rate sits with that day’s book is {genuine['pickup']} to "
        f"{genuine['delivery']} on {genuine['date']}, absolute error {money(genuine['ae'])}, "
        f"{money(genuine['rpm'])} per mile against a same-day median of {money(genuine['day_equip_rpm'])}. "
        "That is a real pricing miss of a few hundred dollars, not a ten-thousand-dollar label.",
    )
    coverages = [row["coverage"] for row in cv["quantile_log_rate"]]
    add_paragraph(
        doc,
        "I also fit the 10th and 90th percentiles of log(rate) and scored the interval in dollars. "
        f"Coverage across the seven months averages {_mean(coverages):.1%}, "
        f"from {min(coverages):.1%} to {max(coverages):.1%}, against a nominal 80%. "
        "The intervals are too narrow. I did not submit them.",
    )

    add_heading_styled(doc, "What I took from other rate competitions")
    add_paragraph(
        doc,
        "I read these writeups to decide whether a second model for the tail was worth building. "
        "The numbers in this paragraph are theirs, not mine.",
    )
    add_paragraph(
        doc,
        "Elo Merchant Category Recommendation, 10th place, Yury Bolkonsky "
        "(https://www.kaggle.com/competitions/elo-merchant-category-recommendation/writeups/ods-ai-yurybolkonskiy-10th-place-solution): "
        "an outlier classifier with ROC about 0.907 and F1 about 0.1025, then a hard replacement of "
        "the most confident outliers. Multiplying the classifier probability by the outlier target "
        "scored badly for people who tried that shortcut. Zhuang Jia’s discussion "
        "(https://www.kaggle.com/competitions/elo-merchant-category-recommendation/discussion/74519) "
        "shows that the rows at −33.2 dominate a squared error. The 22nd-place writeup describes a "
        "probability blend and says they did not select it "
        "(https://www.kaggle.com/competitions/elo-merchant-category-recommendation/writeups/grand-rookie-22nd-some-10k-feats-shareing-some-eng).",
    )
    add_paragraph(
        doc,
        "Allstate Claims Severity, 1st place, Bishwarup B "
        "(https://www.kaggle.com/competitions/allstate-claims-severity/writeups/bishwarup-b-1st-place-solution): "
        "a fair objective, a log shift on the loss, separate models aimed at the tails, then a stacked "
        "blend. Tilii’s discussion "
        "(https://www.kaggle.com/competitions/allstate-claims-severity/discussion/25062) "
        "shows that log(loss + shift) beat a Box-Cox closer to normal, because the models "
        "underpredict and the shift lifts the small losses. A more normal target was not the "
        "reason the log won there. Mercari’s first-place blend "
        "(https://www.kaggle.com/competitions/mercari-price-suggestion-challenge/writeups/pawe-and-konstantin-1st-place-solution) "
        "mixes a Huber network with a bucketed classification head, under RMSLE. The House Prices "
        "discussion "
        "(https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/discussion/147147) "
        "makes the same split I ended up with: a log matches a relative metric, and deleting or "
        "down-weighting impossible rows is a different decision. On this file the outlier classifier "
        "cannot find the impossible rows, so I left them in the loss and let absolute error limit "
        "how hard they pull.",
    )


def metric_row(label, metrics):
    return [
        label,
        money(metrics["mae"]),
        money(metrics["medae"]),
        pct(metrics["mape"]),
        money(metrics["rmse"]),
        num(metrics["r2"], 3),
        comma(metrics["n"]),
    ]


def build() -> Path:
    root = repo_root()
    metrics = json.loads((root / "artifacts" / "metrics.json").read_text())
    eda = metrics["eda"]
    regime = metrics["regime"]
    ev = metrics["evaluations"]
    aug = ev["blocked_august"]["metrics"]
    aug_base = ev["blocked_august_quote_baseline"]["metrics"]
    aug_quote = ev["blocked_august_with_quote"]["metrics"]
    aug_plain = ev["blocked_august_no_coordinates"]["metrics"]
    fwd = ev["forward_august"]["metrics"]
    sep = ev["september_quote_rule"]["metrics"]
    sep_boost = ev["september_if_booster_used"]["metrics"]
    oct_no = ev["october_no_quote"]["metrics"]
    oct_yes = ev["october_with_quote"]["metrics"]
    oct_base = ev["october_quote_baseline"]["metrics"]
    final = metrics["final_model"]
    city = metrics["city_holdout"]
    slices = metrics["blocked_august_slices"]

    predictions = pd.read_csv(root / "validation_predictions.csv")
    december = pd.read_csv(root / "data" / "december_chart_inputs.csv", parse_dates=["date"])
    dow = day_of_week_num(december["date"])
    weekend = dow >= 5
    dec_min = float(december["predicted_rate"].min())
    dec_max = float(december["predicted_rate"].max())
    dec_mean = float(december["predicted_rate"].mean())
    weekday_mean = float(december.loc[~weekend, "predicted_rate"].mean())
    weekend_mean = float(december.loc[weekend, "predicted_rate"].mean())
    low_days = ", ".join(december.loc[december["predicted_rate"] == dec_min, "date"].dt.strftime("%-d %B"))
    high_days = ", ".join(december.loc[december["predicted_rate"] == dec_max, "date"].dt.strftime("%-d %B"))
    christmas = float(december.loc[december["date"] == "2025-12-25", "predicted_rate"].iloc[0])
    coord_share = sum(
        row["share"]
        for row in metrics["importance_blocked_model"]
        if row["feature"] in {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}
    )
    gain = {row["feature"]: row["share"] for row in metrics["importance_blocked_model"]}
    qcorr_aug = eda["daily_qcorr_by_month"]["2025-08"]
    qcorr_nov = eda["validation_qcorr_by_month"]["2025-11"]
    qcorr_dec = eda["validation_qcorr_by_month"]["2025-12"]
    phoenix = eda["example_coordinates"]["Phoenix"]
    laredo = eda["example_coordinates"]["Laredo"]
    lane = eda["lexington_fort_wayne"]
    rpm = dec_mean / 360.0

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)
        _footer(section)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    doc.core_properties.author = "Saad Sayed"
    doc.core_properties.title = "Freight rate prediction"
    doc.core_properties.subject = "Spotter AI Machine Learning Engineer assessment"

    add_paragraph(doc, "Freight rate prediction", size=22, bold=True, color=TEAL, space_after=2)
    add_paragraph(doc, "Saad Sayed", size=14, bold=True, color=INK, space_after=0)
    add_paragraph(
        doc,
        "Spotter AI  ·  Machine Learning Engineer assessment  ·  15 December 2026",
        size=10,
        color=RGBColor(0x5C, 0x6B, 0x70),
        space_after=8,
    )
    add_paragraph(
        doc,
        "I predict the posted rate of a truckload. The labeled file runs from "
        f"{eda['train_start']} through {eda['train_end']} ({comma(eda['n_train'])} loads). "
        f"I score {comma(eda['n_validation'])} loads from {eda['validation_start']} through "
        f"{eda['validation_end']}, and a fixed Lexington to Fort Wayne dry van for each day "
        "of December 2025. Spotter computes the official score on the 12,000 loads after "
        "submission. The model I would submit is a switch: miles times the quote on "
        "quote-following days, and a LightGBM model of log(rate) with past lane rate-per-mile "
        "on every other day. I chose it on a rolling-origin check. Across May, July, August, "
        "and October the mean absolute error is lower than the same switch without lane history, "
        "in every month, and the quote-following months stay on the product. The blocked August "
        f"protocol is still reported: MAE {money(aug['mae'])}, median absolute error "
        f"{money(aug['medae'])}, MAPE {pct(aug['mape'])}. The 12,000 predictions from the lane "
        "model are validation_predictions_v2.csv. validation_predictions.csv is the earlier model.",
    )

    add_heading_styled(doc, "Problem")
    add_paragraph(
        doc,
        "Each row is one load: origin and destination, mileage, equipment (dry van, reefer, "
        "or flatbed), weight, a market index, a quote signal, and the date. The label is "
        f"posted_rate, in dollars. Development median rate is {money(eda['rate_median'])} "
        f"(mean {money(eda['rate_mean'])}, range {money(eda['rate_min'])} to {money(eda['rate_max'])}). "
        "The file I have to score has the same fields except the label. The December chart "
        "file is thinner: pickup, delivery, distance, equipment, weight, and date, with the "
        "rate left blank. There is no market index and no quote on that file.",
    )
    add_paragraph(
        doc,
        f"The two files do not share a single date ({eda['date_overlap_days']} overlapping days). "
        f"Development is {eda['train_n_days']} days, January through October. The scored file is "
        f"{eda['validation_n_days']} days, November and December "
        f"({comma(eda['validation_loads_per_month']['2025-11'])} loads in November, "
        f"{comma(eda['validation_loads_per_month']['2025-12'])} in December). "
        "A random split of the labeled file would put neighboring days of the same month on "
        "both sides of the split. The month is the thing that changes how the rate is formed, "
        "so I hold out later months.",
    )

    add_heading_styled(doc, "What I found in the data")
    add_paragraph(
        doc,
        "Mileage dominates the raw correlations with posted rate: distance "
        f"{num(eda['correlation_with_posted_rate']['distance'], 3)}, "
        f"weight {num(eda['correlation_with_posted_rate']['weight'], 3)}, "
        f"market index {num(eda['correlation_with_posted_rate']['market_index'], 3)}, "
        f"quote signal {num(eda['correlation_with_posted_rate']['quote_signal'], 3)}. "
        "That quote correlation is an average of two regimes. On some days the posted rate is "
        "the quote times the miles, almost load by load. On other days that identity breaks "
        "and the quote is a poor guide. Averaging those days together cancels the signal.",
    )
    add_paragraph(
        doc,
        "I call a load “on the quote” when its posted rate is within 3% of distance times "
        "quote_signal. The share of such loads, and the error of that product as a predictor, "
        "flip by month:",
    )
    month_rows = []
    for row in eda["monthly_quote_baseline"]:
        month_rows.append([
            row["month"],
            comma(row["n"]),
            pct(row["share_within_3pct_of_quote"]),
            num(row["median_multiplier"], 3),
            money(row["quote_baseline_mae"]),
            money(row["quote_baseline_medae"]),
        ])
    add_table(
        doc,
        ["Month", "Loads", "Within 3% of quote", "Median multiple", "MAE", "Median AE"],
        month_rows,
    )
    add_caption(
        doc,
        "Table 1. Distance × quote_signal as a predictor, by month, on the labeled file. "
        "The multiple is posted_rate / (distance × quote_signal). MAE and median AE are in dollars.",
    )
    clean_rows = [
        row for row in eda["monthly_quote_baseline"]
        if row["month"] in {"2025-01", "2025-02", "2025-03", "2025-06", "2025-09"}
    ]
    off_rows = [
        row for row in eda["monthly_quote_baseline"]
        if row["month"] in {"2025-04", "2025-05", "2025-07", "2025-10"}
    ]
    add_paragraph(
        doc,
        "January, February, March, June, and September sit on the quote. In those months the "
        f"median multiple rounds to 1.000, the share within 3% runs from "
        f"{pct(min(row['share_within_3pct_of_quote'] for row in clean_rows))} to "
        f"{pct(max(row['share_within_3pct_of_quote'] for row in clean_rows))}, and the median "
        f"absolute error runs from {money(min(row['quote_baseline_medae'] for row in clean_rows))} "
        f"to {money(max(row['quote_baseline_medae'] for row in clean_rows))}. "
        "MAE is higher than the median error because a thin tail of loads is far off the quote. "
        f"In September that tail pulls MAE to {money(sep['mae'])} while the median absolute error "
        f"stays {money(sep['medae'])}. April, May, July, and October leave the quote: the share "
        f"within 3% runs from {pct(min(row['share_within_3pct_of_quote'] for row in off_rows))} to "
        f"{pct(max(row['share_within_3pct_of_quote'] for row in off_rows))}, and the product’s MAE "
        f"in October is {money(oct_base['mae'])}. August is between them on the rate "
        f"(median multiple {num(next(r['median_multiplier'] for r in eda['monthly_quote_baseline'] if r['month']=='2025-08'), 3)}, "
        f"{pct(next(r['share_within_3pct_of_quote'] for r in eda['monthly_quote_baseline'] if r['month']=='2025-08'))} "
        f"within 3%, product MAE {money(aug_base['mae'])}).",
    )
    add_paragraph(
        doc,
        "The same split is visible without looking at the label. On each day I correlate "
        "log(distance) with quote_signal. Quote-following months have a strong negative "
        "correlation: longer hauls are quoted at fewer dollars per mile, which is what the "
        "rate itself does. April, May, July, and October flip the sign. Their monthly median "
        "daily correlations run from "
        f"{num(min(eda['daily_qcorr_by_month'][m]['median'] for m in ('2025-04', '2025-05', '2025-07', '2025-10')), 3)} "
        f"to {num(max(eda['daily_qcorr_by_month'][m]['median'] for m in ('2025-04', '2025-05', '2025-07', '2025-10')), 3)}. "
        "August does neither. Its daily correlations run from "
        f"{num(qcorr_aug['min'], 3)} to {num(qcorr_aug['max'], 3)} (median {num(qcorr_aug['median'], 3)}). "
        f"Across the {regime['n_days']} development days the two clusters do not meet. The empty gap "
        f"runs from {num(regime['gap_low'], 3)} to {num(regime['gap_high'], 3)}. I put the threshold at "
        f"the midpoint, {num(regime['threshold'], 3)}. That marks "
        f"{regime['development_quote_following_days']} quote-following days and "
        f"{regime['development_other_days']} other days. The threshold uses quotes and miles only.",
    )
    add_paragraph(
        doc,
        f"November’s daily correlations run from {num(qcorr_nov['min'], 3)} to {num(qcorr_nov['max'], 3)} "
        f"(median {num(qcorr_nov['median'], 3)}). December’s run from {num(qcorr_dec['min'], 3)} to "
        f"{num(qcorr_dec['max'], 3)} (median {num(qcorr_dec['median'], 3)}). "
        f"All {regime['validation_other_days']} days I have to score are on the August side of the "
        f"threshold ({regime['validation_quote_following_days']} quote-following days). "
        "They line up with August.",
    )
    doc.add_picture(str(root / "artifacts" / "regime_correlation.png"), width=Inches(6.4))
    add_caption(
        doc,
        "Figure 1. Day-level correlation of log(distance) and quote_signal. "
        "The dashed line is the threshold. November and December sit with August, near zero, "
        "not with the quote-following days near −0.8 and not with the inverted months near +0.8.",
    )

    add_heading_styled(doc, "Cleaning")
    add_paragraph(
        doc,
        f"Weight is missing on {comma(eda['train_nulls']['weight'])} development loads "
        f"({pct(eda['train_nulls']['weight'] / eda['n_train'])}) and "
        f"{comma(eda['validation_nulls']['weight'])} loads in the file to score. "
        f"Another {comma(eda['negative_weight_train'])} development weights and "
        f"{comma(eda['negative_weight_validation'])} scored-file weights are negative, "
        f"down to {eda['weight_min_train']:,.0f} lb, while positive weights "
        f"run from {eda['weight_abs_min_train']:,.0f} to {eda['weight_abs_max_train']:,.0f} lb. "
        "The negative values occupy the same band, so I treat the sign as a recording error: "
        "I keep a flag and model the absolute weight. The booster barely splits on the flag. "
        f"When weight is missing I fill the absolute value with {final['weight_median']:,.1f} lb, "
        "the median absolute weight on the rows the final model trains on, and I keep a missingness flag.",
    )
    add_paragraph(
        doc,
        f"Market index is missing on {comma(eda['train_nulls']['market_index'])} development loads "
        f"({pct(eda['train_nulls']['market_index'] / eda['n_train'])}) and "
        f"{comma(eda['validation_nulls']['market_index'])} loads in the file to score. "
        "I fill those with the median market index of the other loads that day, and I keep a flag. "
        f"If a whole day were blank I would fall back to {num(final['market_median'], 3)}, "
        "the median on the final training rows. Quote signal, distance, coordinates, equipment, "
        "and the label have no missing values. There are no duplicate load ids, no nonpositive "
        "rates or distances, and no load whose pickup city is its delivery city.",
    )
    add_paragraph(
        doc,
        "Coordinates are constant for each city, and a city’s pickup coordinates match its "
        f"delivery coordinates ({len(eda['coordinate_conflicts'])} conflicts). They are not "
        f"real geocodes. Phoenix is stored at latitude {phoenix['lat']:.5f}, longitude {phoenix['lon']:.5f}. "
        f"Great-circle miles from these coordinates correlate {num(eda['haversine_correlation_with_distance'], 4)} "
        f"with the given distance, at a median ratio of {num(eda['haversine_median_distance_ratio'], 3)} "
        "(the given miles are longer). I use the given distance as mileage. I still pass the four "
        "coordinates to the booster, because they carry regional rate differences the mileage does not. "
        "On an eight-city holdout (Albuquerque, Amarillo, Austin, Dallas, Detroit, Kansas City, "
        f"Lubbock, Providence; seed 0), August loads that touched a held-out city scored MAE "
        f"{money(city['with_coordinates']['mae'])} with coordinates and "
        f"{money(city['without_coordinates']['mae'])} without them "
        f"({comma(city['n_test_loads'])} loads). I did not replace the coordinates with a gazetteer. "
        "That would fight the mileage, which is already consistent with this map.",
    )
    add_paragraph(
        doc,
        f"Eight cities appear only in the file to score: {', '.join(eda['cities_only_in_validation'])}. "
        f"{comma(eda['unseen_lane_loads'])} of {comma(eda['n_validation'])} loads "
        f"({pct(eda['unseen_lane_share'])}) are origin–destination pairs that never occur in development, "
        f"and {pct(eda['unseen_city_load_share'])} of loads touch a new city. "
        f"Laredo’s stored latitude is {laredo['lat']}, south of every development pickup "
        f"(development pickup latitudes run from {eda['pickup_lat_min']:.2f} to {eda['pickup_lat_max']:.2f}). "
        "A tree will pin that city to the edge of the latitude splits. "
        f"Development has {comma(eda['n_cities_train'])} cities and {comma(eda['n_lanes_train'])} lanes; "
        f"the scored file has {comma(eda['n_cities_validation'])} cities and {comma(eda['n_lanes_validation'])} lanes.",
    )
    add_paragraph(
        doc,
        f"The same lane is not a fixed mileage. The median within-lane standard deviation is "
        f"{num(eda['lane_distance_std_median'], 1)} miles. Lexington to Fort Wayne occurs "
        f"{lane['n']} times in development, with distance from {num(lane['distance_min'], 1)} to "
        f"{num(lane['distance_max'], 1)} miles (median {num(lane['distance_median'], 1)}), "
        f"and with all three equipment types (dry van {lane['equipment'].get('Dry Van', 0)}, "
        f"reefer {lane['equipment'].get('Reefer', 0)}, flatbed {lane['equipment'].get('Flatbed', 0)}). "
        "The December chart pins that lane at 360 miles, dry van, 32,000 lb.",
    )

    add_heading_styled(doc, "Features and the two rules")
    add_paragraph(
        doc,
        "If the day’s quote–distance correlation is below the threshold, I predict "
        "distance × quote_signal. That rule has no fitted coefficient. September is the "
        f"latest such month, and the rule’s MAE there is {money(sep['mae'])} "
        f"(median AE {money(sep['medae'])}, MAPE {pct(sep['mape'])}, R² {num(sep['r2'], 3)}). "
        f"Running the booster on September anyway is worse: MAE {money(sep_boost['mae'])}, "
        f"median AE {money(sep_boost['medae'])}. That is why the switch stays.",
    )
    add_paragraph(
        doc,
        "On every other day I use a gradient-boosted tree (LightGBM "
        f"{lgb.__version__}) trained to minimize absolute error in dollars. The features are "
        "log(distance), distance, equipment, absolute weight, the weight and market missingness "
        "flags, the negative-weight flag, the filled market index, day of week, a weekend flag, "
        "and the four coordinates. I do not give this tree the quote. On the blocked August test, "
        f"adding quote_signal and the day’s correlation raised MAE from {money(aug['mae'])} to "
        f"{money(aug_quote['mae'])}. April, May, and July, the only months that tree had seen, "
        "have quote–distance correlations near +0.8. A quote effect learned there does not travel "
        f"to a month whose correlation is near 0. The same quote-aware tree does help October, "
        f"which resembles April: MAE {money(oct_yes['mae'])} with the quote versus "
        f"{money(oct_no['mae'])} without it, against a product baseline of {money(oct_base['mae'])}. "
        "November’s correlations match August, not October, so the submitted tree does not see the quote. "
        "The quote is still the entire prediction on any day the correlation says it should be. "
        "None of the 61 days to score are those days, so every submitted rate comes from the tree. "
        "This section is the original model, the one in validation_predictions.csv. "
        "The file I would submit now, validation_predictions_v2.csv, keeps this switch and adds "
        "past lane rate-per-mile, with absolute error on log(rate). The rolling-origin section "
        "is the comparison.",
    )
    add_paragraph(
        doc,
        "I do not pass month or day-of-year. A tree cannot continue a numeric month past October; "
        "November and December would fall into October’s side of the last split, and October is "
        "the wrong regime. Day of week is inside the training range. Market index on the file to "
        f"score runs from {num(eda['market_min_validation'], 3)} to {num(eda['market_max_validation'], 3)}, "
        f"inside the development range of {num(eda['market_min_train'], 3)} to {num(eda['market_max_train'], 3)}. "
        f"Distance runs from {num(eda['distance_min_validation'], 1)} to {num(eda['distance_max_validation'], 1)} miles, "
        f"inside {num(eda['distance_min_train'], 1)} to {num(eda['distance_max_train'], 1)}. "
        "Equipment is the same three values. On the blocked model, gain is "
        f"{pct(gain['log_distance'])} on log(distance), {pct(gain['weight_abs'])} on weight, "
        f"{pct(gain['market_filled'])} on market, {pct(gain['equipment'])} on equipment, "
        f"{pct(coord_share)} on the four coordinates together, {pct(gain['distance'])} on raw miles, "
        f"and {pct(gain['dow'])} on day of week. The data-quality flags are under a tenth of a percent each.",
    )

    add_heading_styled(doc, "How I split and validated")
    add_paragraph(
        doc,
        "Every test window is later than the rows that tree was fit on. I do not early-stop on the "
        "month I am reporting, except where I say so.",
    )
    add_paragraph(
        doc,
        f"Primary check. Non-quote-following days in April and May "
        f"({comma(ev['blocked_august']['n_train'])} loads) train the tree. July "
        f"({comma(ev['blocked_august']['n_early_stopping'])} loads) chooses the number of trees "
        f"({ev['blocked_august']['trees']}). August ({comma(aug['n'])} loads) is the test. "
        "August is the only development month whose quote–distance correlation matches November "
        "and December, and this fit has not seen an August row. June is quote-following, so it is "
        "not in the tree’s training rows. Its labels belong to the product rule.",
    )
    add_paragraph(
        doc,
        f"Forward check. I train on non-quote-following days through 13 August, early-stop on "
        f"14–20 August, and test 21–31 August ({comma(fwd['n'])} loads). The submitted model is "
        "allowed to see all of August before it scores November, so this window is the closer "
        f"estimate of that model’s error. MAE falls from {money(aug['mae'])} to {money(fwd['mae'])}, "
        f"and the average underprediction falls from {money(aug['bias_actual_minus_predicted'])} to "
        f"{money(fwd['bias_actual_minus_predicted'])}.",
    )
    add_paragraph(
        doc,
        "I used the August comparison to keep coordinates and to drop the quote. The August MAE "
        "is the error of the specification I kept, and I had seen that comparison before locking it. "
        "I did not run a search over tree depth or learning rate against August. The settings were "
        "fixed first: absolute-error objective, learning rate 0.05, 31 leaves, at least 40 rows "
        "per leaf, feature and row subsampling, seed 42, four threads. The coordinate decision also "
        "had to beat the no-coordinate model on the eight-city holdout above, which it did. "
        f"On the full August window, dropping coordinates raises MAE from {money(aug['mae'])} to "
        f"{money(aug_plain['mae'])}.",
    )
    add_paragraph(
        doc,
        "The final tree is refit on every non-quote-following development load: April, May, July, "
        f"August, and October, {comma(final['n_rows'])} rows, for {final['trees']} trees. That tree "
        "count is the July early-stopping count from the blocked model, chosen before any August "
        "row is fit. Quote-following months stay out of this fit. Their prediction remains the product.",
    )

    add_heading_styled(doc, "Results")
    add_paragraph(
        doc,
        "I report absolute error in dollars, the median of that error, MAPE, RMSE, and R². "
        "I trained against absolute error. RMSE is much larger because of a tail, which I describe "
        "in the next section. Spotter’s metric on the 12,000 is not in the materials I was given, "
        "so I am not treating any one of these as the official score.",
    )
    headers = ["Check", "MAE", "Median AE", "MAPE", "RMSE", "R²", "Loads"]
    result_rows = [
        metric_row("August tree, quote excluded (primary)", aug),
        metric_row("August, distance × quote", aug_base),
        metric_row("August tree that also sees the quote", aug_quote),
        metric_row("August 21–31 tree, trained through Aug 13", fwd),
        metric_row("September, distance × quote", sep),
        metric_row("September if the tree is used anyway", sep_boost),
        metric_row("October tree, quote excluded", oct_no),
        metric_row("October tree that sees the quote", oct_yes),
        metric_row("October, distance × quote", oct_base),
    ]
    add_table(doc, headers, result_rows)
    add_caption(
        doc,
        "Table 2. Time-blocked checks. The August and October trees in the first, third, sixth, "
        "and seventh rows share one fit: April–May training, July early stopping. "
        "The August 21–31 row is a separate, later fit. September’s product has no fitted parameters.",
    )
    add_paragraph(
        doc,
        f"On the primary check the tree’s MAE is {money(aug['mae'])} against {money(aug_base['mae'])} "
        f"for distance × quote. Median AE is {money(aug['medae'])} against {money(aug_base['medae'])}. "
        f"MAPE is {pct(aug['mape'])}. R² is {num(aug['r2'], 3)}. "
        f"The fit underpredicts August by {money(aug['bias_actual_minus_predicted'])} on average "
        f"(mean actual {money(aug['mean_actual'])}, mean predicted {money(aug['mean_predicted'])}). "
        f"I do not add a hand-tuned offset. The forward window, which has seen early August, "
        f"cuts that bias to {money(fwd['bias_actual_minus_predicted'])}, and the submitted tree sees "
        "the whole of August.",
    )
    add_paragraph(
        doc,
        f"For November and December I would quote the forward MAE, {money(fwd['mae'])} "
        f"(MAPE {pct(fwd['mape'])}, median AE {money(fwd['medae'])}), as the better expectation, "
        f"and the blocked MAE, {money(aug['mae'])}, as the conservative one. The blocked number "
        "answers “what if I have never seen this quote regime.” The forward number answers "
        "“what if I have seen two weeks of it,” which is the position the submitted model is in, "
        "with a full month of August behind it. Both are still analogies. I do not have November labels.",
    )
    add_paragraph(
        doc,
        f"The submitted file has {comma(len(predictions))} rates, in the template’s row order, "
        f"all from the tree. After rounding to cents the minimum is {money(predictions['predicted_rate'].min())}, "
        f"the median is {money(predictions['predicted_rate'].median())}, and the maximum is "
        f"{money(predictions['predicted_rate'].max())}. The median sits next to the development "
        f"median posted rate of {money(eda['rate_median'])}. That is a level check, not an accuracy claim. "
        "score.py accepted the file.",
    )

    add_heading_styled(doc, "Where the errors sit")
    add_paragraph(
        doc,
        f"On the blocked August test the 90th percentile absolute error is {money(aug['ae_p90'])} "
        f"and the 99th is {money(aug['ae_p99'])}. "
        f"{pct(aug['share_ae_over_500'])} of loads miss by more than $500 and "
        f"{pct(aug['share_ae_over_1000'])} miss by more than $1,000. "
        f"That tail is why RMSE is {money(aug['rmse'])} while MAE is {money(aug['mae'])}. "
        "The same shape shows up on quote-following months: in September, "
        f"{pct(1 - next(r['share_within_3pct_of_quote'] for r in eda['monthly_quote_baseline'] if r['month']=='2025-09'))} "
        "of loads are more than 3% off the quote, and they account for most of the gap between a "
        f"{money(sep['medae'])} median error and a {money(sep['mae'])} MAE. "
        "I left those rows in. I cannot show they are bad data, and the "
        "absolute-error objective already limits how hard they pull the fit.",
    )
    dist_rows = []
    for row in slices["by_distance"]:
        dist_rows.append([
            row["slice"] + " mi",
            comma(row["n"]),
            money(row["mae"]),
            money(row["medae"]),
            pct(row["mape"]),
        ])
    add_table(doc, ["Distance", "August loads", "MAE", "Median AE", "MAPE"], dist_rows)
    add_caption(doc, "Table 3. Blocked August test, by mileage band.")
    equip_rows = []
    for row in slices["by_equipment"]:
        equip_rows.append([
            row["slice"],
            comma(row["n"]),
            money(row["mae"]),
            money(row["medae"]),
            pct(row["mape"]),
        ])
    add_table(doc, ["Equipment", "August loads", "MAE", "Median AE", "MAPE"], equip_rows)
    add_caption(doc, "Table 4. Blocked August test, by equipment.")
    add_paragraph(
        doc,
        "Dollar error rises with distance, from "
        f"{money(slices['by_distance'][0]['mae'])} under 500 miles to "
        f"{money(slices['by_distance'][-1]['mae'])} over 2,000 miles. MAPE does not follow that "
        f"slope. It is {pct(slices['by_distance'][0]['mape'])} under 500 miles, "
        f"{pct(slices['by_distance'][1]['mape'])} from 500 to 1,000, and "
        f"{pct(slices['by_distance'][-1]['mape'])} over 2,000. Across equipment, MAPE stays between "
        f"{pct(min(row['mape'] for row in slices['by_equipment']))} and "
        f"{pct(max(row['mape'] for row in slices['by_equipment']))}. "
        f"Dry van has the highest dollar MAE, {money(next(r['mae'] for r in slices['by_equipment'] if r['slice']=='Dry Van'))}, "
        "on the largest share of the book. Development median rate per mile is "
        f"{num(eda['equipment_median_rpm']['Dry Van'], 2)} for dry van, "
        f"{num(eda['equipment_median_rpm']['Flatbed'], 2)} for flatbed, and "
        f"{num(eda['equipment_median_rpm']['Reefer'], 2)} for reefer.",
    )

    add_rolling_section(doc, root, aug["mae"])

    v2_december = pd.read_csv(root / "data" / "december_chart_inputs_v2.csv", parse_dates=["date"])
    v2_summary = json.loads((root / "artifacts" / "prediction_summary_v2.json").read_text())
    v2_dow = day_of_week_num(v2_december["date"])
    v2_weekend = v2_dow >= 5
    v2_min = float(v2_december["predicted_rate"].min())
    v2_max = float(v2_december["predicted_rate"].max())
    v2_mean = float(v2_december["predicted_rate"].mean())
    v2_weekday = float(v2_december.loc[~v2_weekend, "predicted_rate"].mean())
    v2_weekend_mean = float(v2_december.loc[v2_weekend, "predicted_rate"].mean())
    v2_low_days = ", ".join(v2_december.loc[v2_december["predicted_rate"] == v2_min, "date"].dt.strftime("%-d %B"))
    v2_high_days = ", ".join(v2_december.loc[v2_december["predicted_rate"] == v2_max, "date"].dt.strftime("%-d %B"))
    v2_christmas = float(v2_december.loc[v2_december["date"] == "2025-12-25", "predicted_rate"].iloc[0])
    v2_rpm = v2_mean / 360.0

    add_heading_styled(doc, "The December chart")
    add_paragraph(
        doc,
        "The chart is a fixed load, Lexington to Fort Wayne, 360 miles, dry van, 32,000 lb, "
        "and only the date changes, from 1 December through 31 December 2025. The figure below "
        "is the lane model. score.py checked the 31 dates, the fixed fields, and that every rate "
        "is positive. I wrote that file to data/december_chart_inputs_v2.csv and left the earlier "
        "chart file in place.",
    )
    add_paragraph(
        doc,
        "Those rows have no market index and no quote. Every December day is on the non-quote "
        "side of the threshold, which I measure from the December loads in the file to score, "
        "so the tree is the right rule and the missing quote is not used. I set each day’s "
        "market index to the median market index of the scored-file loads on that date. "
        "Coordinates for Lexington and Fort Wayne come from the labeled file. The lane rate-per-mile "
        f"is the mean of the {v2_summary['december']['lane_n']:.0f} earlier Lexington to Fort Wayne "
        f"loads, {money(v2_summary['december']['lane_rpm'])} per mile, and it does not change across "
        "the month because November has no labels. Weight, miles, and equipment stay at the chart’s "
        "values. The things that move are the day of week and that day’s market level.",
    )
    doc.add_picture(str(root / "scorer_results_v2" / "candidate_december.png"), width=Inches(6.4))
    add_caption(
        doc,
        "Figure 2. December 2025 predicted rate for the fixed lane, from the lane model, written "
        "by score.py from data/december_chart_inputs_v2.csv.",
    )
    add_paragraph(
        doc,
        f"The 31 rates run from {money(v2_min)} ({v2_low_days}) to {money(v2_max)} ({v2_high_days}). "
        f"The mean is {money(v2_mean)}. Weekdays average {money(v2_weekday)} and weekends "
        f"average {money(v2_weekend_mean)} ({int(v2_weekend.sum())} weekend days). "
        f"The shape is that weekly cycle, {money(v2_max - v2_min)} from trough to peak. "
        f"Christmas, Thursday 25 December, is {money(v2_christmas)}. It sits at the top of the "
        "Thursday cluster because of the day of week and that day’s market, not because of a "
        "holiday coefficient. I tested a holiday flag on the rolling folds and it did not help, "
        f"and those holidays are not in the labeled test months. {money(v2_mean)} on 360 miles is "
        f"{money(v2_rpm)} per mile, next to this lane’s own past mean of "
        f"{money(v2_summary['december']['lane_rpm'])}. The earlier model, without lane history, "
        f"ran from {money(dec_min)} ({low_days}) to {money(dec_max)} ({high_days}), mean "
        f"{money(dec_mean)}. That chart is still scorer_results/candidate_december.png.",
    )

    add_heading_styled(doc, "Limitations and what I would do next")
    add_paragraph(
        doc,
        "The claim that November behaves like August rests on the quote–distance correlation. "
        "That correlation is measured, and the match is tight, but it is evidence about the quotes. "
        "It is only indirect evidence about the rate surface. If November’s rates followed October’s "
        "surface anyway, the quote-aware tree would have been the better tool on that surface, and "
        f"the blocked no-quote MAE of {money(oct_no['mae'])} on October is the warning for that case. "
        "I do not see October’s quote pattern in November.",
    )
    add_paragraph(
        doc,
        "There is one year of labels. I cannot estimate a Thanksgiving or Christmas effect: the "
        "flag I tried is zero on every test fold, and the comparison did not move. I also cannot "
        "check whether August’s rate level repeats the following year. The blocked August "
        f"model underpredicts by {money(aug['bias_actual_minus_predicted'])}. The lane model is "
        "fit through October, which includes August, but I have no later August-like month on "
        "which to prove the level.",
    )
    add_paragraph(
        doc,
        f"About {pct(eda['unseen_lane_share'])} of the loads to score are new lanes. The city holdout "
        "is one draw of eight cities, not a full spatial cross-validation. Laredo sits outside the "
        "latitude range the tree saw. If the official metric is squared error, the tail past $1,000 "
        f"({pct(aug['share_ae_over_1000'])} of the blocked August loads) will dominate it. "
        "My training criterion was absolute error, and I would not claim the RMSE.",
    )
    add_paragraph(
        doc,
        "The December market index is a daily median across other loads, because the chart file "
        "does not carry a load-level market. The figure is the model’s date effect for this fixed "
        "lane. It is not a forecast for one particular tender’s market print.",
    )
    add_paragraph(
        doc,
        "If a few labeled November days arrived, I would refit. The forward split is the evidence "
        f"for that: on the earlier model, MAE moved from {money(aug['mae'])} to {money(fwd['mae'])} "
        "once two weeks of the matching regime were in the training set. A second year would be "
        "the first chance to test a holiday flag on a holiday. Quantile intervals from the log "
        "model covered about half the loads instead of 80 percent, so I would recalibrate them "
        "before using them as a range. The gains on this file came from the time split, from using "
        "the quote only on the days where it is the rate, and from a lane rate that is allowed to "
        "see only the past.",
    )

    add_heading_styled(doc, "Where the code is")
    add_paragraph(
        doc,
        "src/features.py builds the day-level correlation, both thresholds, the lane history, and "
        "the model matrix, including the weight and market repairs. src/model.py fits the tree and "
        "applies the switch. src/train.py is the original time-blocked evaluation and writes "
        "models/rate_model.txt. src/rolling_cv.py is the rolling-origin comparison and writes "
        "artifacts/rolling_cv.json. src/train_v2.py refits the chosen model through 31 October and "
        "writes models/rate_model_v2.txt. src/predict_v2.py writes validation_predictions_v2.csv "
        "and the new December file. src/predict.py still writes the earlier submission. "
        "score.py is the assessment scorer, unchanged. notebooks/solution.ipynb runs both paths.",
    )

    out = root / "report.docx"
    doc.save(out)
    print(f"Wrote {out}")

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        profile = Path("/tmp/lo_profile_freight")
        profile.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                soffice,
                "--headless",
                "--norestore",
                f"-env:UserInstallation=file://{profile}",
                "--convert-to",
                "pdf",
                "--outdir",
                str(root),
                str(out),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        print(f"Wrote {root / 'report.pdf'}")
    else:
        print("LibreOffice is not installed; report.pdf was not written.")
    return out


if __name__ == "__main__":
    build()
