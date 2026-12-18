"""Common label names, dataset checks and classification scores."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

# Keep the role names in the same order in every classification report.
LABELS = ["Government", "Opposition"]
# Use the same random seed throughout the experiment.
SEED = 42

def load_data(root="outputs"):
    """Load the saved speech text, labels and speech sets. Check that they still match the dataset created in notebook 01."""
    root = Path(root)

    # Read the speech text, other speech information and set assignments separately.
    text = pd.read_csv(
        root / "model_text.tsv.gz",
        sep="\t",
        dtype={"speech_id": str},
        keep_default_na=False,
    )
    meta = pd.read_csv(
        root / "sample_metadata.tsv.gz",
        sep="\t",
        dtype={"speech_id": str},
        keep_default_na=False,
    )
    manifest = pd.read_csv(root / "shared_split_ids.csv", dtype={"speech_id": str})
    # Check that the tables can be matched using unique speech IDs.
    assert (
        text.speech_id.is_unique
        and meta.speech_id.is_unique
        and manifest.speech_id.is_unique
    )
    # Check that the three tables contain exactly the same speech IDs.
    assert (
        set(text.speech_id) == set(meta.speech_id) == set(manifest.speech_id)
    ), "Rebuild shared splits: IDs differ."
    # Join the tables using the speech ID.
    frame = text.merge(meta, on="speech_id", validate="one_to_one").merge(
        manifest, on="speech_id", validate="one_to_one"
    )
    assert frame.label.isin(LABELS).all() and frame.text.str.strip().ne("").all()

    # Check that the clean speech text has not changed.
    actual = frame.text.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    assert actual.eq(frame.text_hash).all(), "Text changed; rebuild exports and splits."

    # Check that the speeches and their labels and sets match the saved record.
    signature = hashlib.sha256(
        frame.sort_values("speech_id")[["speech_id", "text_hash", "label", "partition"]]
        .to_csv(index=False)
        .encode()
    ).hexdigest()
    # Check that the saved speech IDs, texts, labels and sets have not changed.
    assert (
        signature
        == json.loads((root / "shared_split_config.json").read_text())["signature"]
    ), "Dataset changed; rebuild split manifest."

    assert set(frame.partition) == {"train", "validation", "test", "term8"}
    assert frame.loc[frame.partition.ne("term8"), "term"].between(1, 7).all()
    assert frame.loc[frame.partition.eq("term8"), "term"].eq(8).all()
    assert frame.groupby("text_hash").partition.nunique().max() == 1
    for name, part in frame.groupby("partition"):
        assert set(part.label) == set(LABELS), f"{name} missing a class"
    frame["date"] = pd.to_datetime(frame.date)
    return frame.sort_values("speech_id").reset_index(drop=True)

def scores(truth, prediction):
    """Calculate how accurately the model predicts Government and Opposition. Macro scores give both roles equal weight; weighted scores account for the number of speeches in each role."""

    # Compare the actual and predicted role for each speech.
    report = classification_report(
        truth, prediction, labels=LABELS, output_dict=True, zero_division=0
    )
    result = {
        "accuracy": accuracy_score(truth, prediction),
        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
    }

    for avg, key in [("macro avg", "macro"), ("weighted avg", "weighted")]:
        for metric in ["precision", "recall", "f1-score"]:
            # Calculate an average score for the two roles.
            result[key + "_" + metric.replace("-score", "")] = report[avg][metric]
    return result

def evaluate(part, prediction, folder, name):
    """Save each speech's predicted and actual role, the confusion matrix and classification scores."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    prediction = np.asarray(prediction)
    assert len(part) == len(prediction) and set(prediction) <= set(LABELS)
    result = {"evaluation": name, "n": len(part), **scores(part.label, prediction)}
    # Compare the actual and predicted role for each speech.
    report = classification_report(
        part.label, prediction, labels=LABELS, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.to_csv(folder / f"{name}_classification_report.csv")

    pd.DataFrame(
        {
            "speech_id": part.speech_id.to_numpy(),
            "true_label": part.label.to_numpy(),
            "predicted_label": prediction,
        }
    ).to_csv(folder / f"{name}_predictions.csv", index=False)

    pd.DataFrame(
        # Rows are the actual roles and columns are the predicted roles.
        confusion_matrix(part.label, prediction, labels=LABELS),
        index=LABELS,
        columns=LABELS,
    ).to_csv(folder / f"{name}_confusion_matrix.csv")
    (folder / f"{name}_scores.json").write_text(json.dumps(result, indent=2))
    print(classification_report(part.label, prediction, labels=LABELS, zero_division=0))
    return result
