from pathlib import Path
from hashlib import sha256
from scipy.special import expit, logit
import numpy as np
import pandas as pd
import sys
import xml.etree.ElementTree as ET

TEXT_PATH = "gnome_infer/results/gnome_predictions_by_id.csv"
PU_PATH = "PULearning/gnome-average_predictions.csv"
DISORDER_PATH = "disorder/disorder_predictions.csv"
HEATMAP_PATH = "disorder/GNoME_disorder_heatmap.svg"
SCORES = "31_gnome_fusion_disorder.csv.gz"
HEATMAP = "32_gnome_pettifor_cells.csv"
SUMMARY = "Table_S14_gnome_screening.csv"
ELEMENT_COUNTS = "34_gnome_element_count_summary.csv"


def comparison_outputs(scores, folder):
    fusion = scores.loc[scores["Final fusion"].notna()]
    below = fusion.loc[~fusion.Shortlisted, "Disorder class"]
    selected = fusion.loc[fusion.Shortlisted, "Disorder class"]
    metrics = {
        "Below-cutoff IDs": len(below),
        "Below-cutoff predicted ordered": int(below.eq("Ordered").sum()),
        "Below-cutoff predicted disordered": int(below.eq("Disordered").sum()),
        "Below-cutoff without disorder score": int(below.eq("Unscored").sum()),
        "Predicted ordered share below cutoff": below.eq("Ordered").mean(),
        "Predicted disordered share below cutoff": below.eq("Disordered").mean(),
        "Predicted disordered share difference (shortlist minus below cutoff)": (
            selected.eq("Disordered").mean() - below.eq("Disordered").mean()),
    }
    counts = (fusion.groupby("Number of elements")["Shortlisted"]
              .agg(total="size", shortlisted="sum").reset_index())
    counts["below_cutoff"] = counts["total"] - counts["shortlisted"]
    counts.to_csv(folder / ELEMENT_COUNTS, index=False)
    metrics["Fig. 5d inset plotted IDs"] = int(fusion[["Disorder score", "Final fusion"]].dropna().shape[0])
    return metrics


def fit_score(frame, coefs, stage):
    weights = coefs.loc[stage].drop("intercept")
    values = frame.loc[:, weights.index].to_numpy()
    return expit(coefs.loc[(stage, "intercept")] + logit(np.clip(values, 1e-7, 1 - 1e-7)) @ weights.to_numpy())


def structure_index(frame, key):
    ids = frame[key].str.strip().str.lower()
    assert ids.str.fullmatch(r"[0-9a-f]{10}").all(), key
    return frame.assign(structure_id=ids).drop(columns=key if key != "structure_id" else []).set_index(
        "structure_id", verify_integrity=True)


def extract_cells(path):
    mesh = next(element for element in ET.parse(path).iter() if element.get("id") == "QuadMesh_1")
    n = int(np.sqrt(len(mesh)))
    assert n * n == len(mesh) and n == 104
    colors = [element.get("style").split("fill: ")[1].split(";")[0] for element in mesh]
    return pd.DataFrame({"pettifor_x": np.tile(np.arange(n), n), "pettifor_y": np.repeat(np.arange(n), n),
                         "svg_hex_color": colors})


def prepare_gnome(project, manuscript, output):
    coefs = pd.read_csv(manuscript / "tables/Table_S5_frozen_fusion_coefficients.csv").set_index(
        ["stage", "variable"])["coef"]
    reps = coefs.loc["text"].drop("intercept").index.tolist()
    raw = {f"S_text_{rep}_raw": rep for rep in reps}
    text = structure_index(pd.read_csv(project / TEXT_PATH, dtype={"id": str},
        usecols=["id", "formula", "nelements", "S_text_fused_six", "slices_missing", *raw]), "id")
    pu = structure_index(pd.read_csv(project / PU_PATH, dtype={"ID": str}), "ID")
    disorder = structure_index(pd.read_csv(project / DISORDER_PATH, dtype={"structure_id": str},
        usecols=["structure_id", "predicted_disorder", "status"]), "structure_id")
    inputs = text.rename(columns={**raw, "nelements": "Number of elements"})
    assert inputs["Number of elements"].ge(1).all()
    count = inputs.formula.str.findall(r"[A-Z][a-z]?").map(lambda atoms: len(set(atoms)))
    assert count.eq(inputs["Number of elements"]).all()
    for col in list(raw.values()) + ["S_text_fused_six"]:
        assert inputs[col].dropna().between(0, 1).all(), col
    inputs["slices"] = inputs["slices"].mask(inputs.slices_missing.eq(1)).fillna(inputs.composition)
    assert pu["average_prediction"].dropna().between(0, 1).all()
    assert disorder["predicted_disorder"].dropna().between(0, 1).all()
    inputs["Text fusion"] = fit_score(inputs, coefs, "text")
    inputs["PU raw"] = pu["average_prediction"]
    inputs["PU calibrated"] = fit_score(inputs, coefs, "pu")
    inputs["Final fusion (manuscript Text)"] = fit_score(inputs, coefs, "final")
    # Match the supplied GNoME figure's deployment, using the archived Text score.
    deployment = inputs.assign(**{"Text fusion": inputs["S_text_fused_six"]})
    inputs["Final fusion"] = fit_score(deployment, coefs, "final")
    inputs["Disorder score"] = disorder["predicted_disorder"].where(disorder.status.eq("success"))
    threshold = float(pd.read_csv(manuscript / "tables/Table_5_frozen_screening.csv").set_index(
        "model").loc["Final fusion", "threshold"])
    inputs["Shortlisted"] = inputs["Final fusion"].ge(threshold)
    inputs["Disorder class"] = np.select(
        [inputs["Disorder score"].isna(), inputs["Disorder score"].ge(.5)],
        ["Unscored", "Disordered"], default="Ordered")
    keep = ["formula", "Number of elements", "S_text_fused_six", "Text fusion", "PU raw", "PU calibrated",
            "Final fusion (manuscript Text)", "Final fusion",
            "Disorder score", "Shortlisted", "Disorder class"]
    scores = inputs[keep].rename(columns={"S_text_fused_six": "Text archive score"})
    selected = scores.loc[scores.Shortlisted, "Disorder class"]
    summary = {
        "Text input IDs": len(text),
        "PU input IDs": len(pu),
        "Disorder input IDs": len(disorder),
        "IDs with both fusion inputs": int(scores["Final fusion"].count()),
        "Fusion-scored IDs with disorder scores": int(scores.dropna(subset=["Final fusion", "Disorder score"]).shape[0]),
        "Frozen final-fusion cutoff": threshold,
        "Shortlisted IDs": len(selected),
        "Reference shortlisted IDs with manuscript Text branch": int(
            scores["Final fusion (manuscript Text)"].ge(threshold).sum()),
        "Shortlisted with disorder score": int(selected.ne("Unscored").sum()),
        "Shortlisted predicted ordered": int(selected.eq("Ordered").sum()),
        "Shortlisted predicted disordered": int(selected.eq("Disordered").sum()),
        "Shortlisted without disorder score": int(selected.eq("Unscored").sum()),
        "Disorder classification cutoff": .5,
    }
    scored_count = summary["IDs with both fusion inputs"]
    summary["Shortlisted share of fusion-scored IDs"] = len(selected) / scored_count if scored_count else np.nan
    if len(selected):
        summary["Predicted ordered share of shortlist"] = selected.eq("Ordered").mean()
        summary["Predicted disordered share of shortlist"] = selected.eq("Disordered").mean()
    data, tables = output / "data", output / "tables"
    data.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    scores.to_csv(data / SCORES, float_format="%.12g", compression={"method": "gzip", "mtime": 0})
    summary.update(comparison_outputs(scores, data))
    cells = extract_cells(project / HEATMAP_PATH)
    cells.to_csv(data / HEATMAP, index=False)
    summary["Heatmap cells with an encoded color other than missing"] = int(cells.svg_hex_color.ne("#f2f2f2").sum())
    pd.Series(summary, name="value").rename_axis("metric").to_csv(tables / SUMMARY)
    files = [TEXT_PATH, PU_PATH, DISORDER_PATH, HEATMAP_PATH, "disorder/plot_gnome_disorder.py",
             "gnome_infer/results/fusion_params.json"]
    manifest = pd.DataFrame({"path": files, "sha256": [sha256((project / f).read_bytes()).hexdigest() for f in files]})
    manifest.to_csv(data / "33_gnome_source_manifest.csv", index=False)
    print(pd.Series(summary).to_string(float_format=lambda x: format(x, ".15g")))
    print("archive Text scores vs frozen mean abs diff", (scores["Text archive score"]-scores["Text fusion"]).abs().mean())
    print("source score stats", scores.describe().round(4))
    print("outside matching", len(pu.index.difference(text.index)), len(disorder.index.difference(text.index)))
    return summary


if __name__ == "__main__":
    project, manuscript, output = map(Path, sys.argv[1:])
    prepare_gnome(project, manuscript, output)

