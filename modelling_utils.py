"""Common functions for fitting the SVMs and baselines, preparing model inputs and evaluating predictions."""
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import hashlib
import json
import os
import re
import sqlite3
import zlib

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import LinearSVC

from chronological_utils import load_original, load_chronological, signature_for
from shared import LABELS, SEED

# The earlier speeches are divided into training, validation and internal test sets.
HISTORICAL = ("train", "validation", "test")
# The later test data is evaluated for all parties and separately for seen and unseen parties.
SCOPES = ("full", "restricted", "unseen")
EVALUATIONS = ("validation", "test", *(f"term8_{s}" for s in SCOPES))
# Record which data was used for fitting each evaluated model.
FIT_SCOPE = {"validation": "train", "test": "train",
             **{f"term8_{s}": "terms1_7" for s in SCOPES}}
METRIC_NAMES = (
    "accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
    "weighted_precision", "weighted_recall", "weighted_f1",
)
# Keep results from different models in separate folders.
MODEL_DIRS = {
    "TF-IDF + SVM (surface)": "svm_surface",
    "TF-IDF + SVM (lemmas)": "svm_lemma",
    "SlovakBERT": "SlovakBERT",
    "XLM-R_base": "XLM-R_base",
    "Majority": "baseline_majority",
    "Stratified random": "baseline_stratified",
    "Party-majority (metadata only)": "baseline_party",
}

def experiment_run_root():
    """Choose the folder where the results of this experiment are saved."""
    run_id = os.environ.get("THESIS_RUN_ID", "thesis_final_v1")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("THESIS_RUN_ID must be a simple run-directory name.")
    return Path("model_results") / run_id

def require(condition, message):
    # Stop with an explanation if an expected condition is not met.
    if not condition:
        raise ValueError(message)

def ordered(frame):
    # Sort speeches by ID so results can be matched consistently.
    return frame.sort_values("speech_id").reset_index(drop=True).copy()

def sha_file(path):
    # Calculate a code from a file's contents to detect later changes.
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path, data):
    # Save information in a structured text file.
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                    allow_nan=False, default=str) + "\n", encoding="utf-8")

def read_json(path):
    # Read the information from a saved JSON file.
    return json.loads(Path(path).read_text(encoding="utf-8"))

def software_versions():
    # Record which versions of the Python packages are being used.
    import platform
    packages = ("numpy", "pandas", "scikit-learn", "joblib", "stanza", "torch",
                "transformers", "datasets", "accelerate", "tokenizers", "openpyxl")
    result = {"python": platform.python_version()}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            pass
    return result

def load_experiment(data_dir="outputs"):
    """Load the fixed historical and chronological speech sets. Check that they still match the dataset selected in notebook 01."""
    data_dir = Path(data_dir)
    original, signature = load_original(data_dir)
    split_config = read_json(data_dir / "shared_split_config.json")
    require(split_config.get("seed") == SEED, "Unexpected saved split seed")
    cohorts, manifest = load_chronological(data_dir, original, signature)
    require(set(original.partition) == {*HISTORICAL, "term8"}, "Unexpected partitions")
    require(original.groupby("text_hash").partition.nunique().max() == 1,
            "An exact cleaned transcript crosses partition boundaries")
    for name, part in original.groupby("partition"):
        require(set(part.label) == set(LABELS), f"{name}: both classes are required")
        require(part.text.str.strip().ne("").all(), f"{name}: empty cleaned text")
        require(pd.to_numeric(part.words, errors="raise").ge(15).all(),
                f"{name}: speech below the established word minimum")
    require(set(cohorts["full"].label) == set(LABELS), "Full Term 8 requires both roles")
    require(cohorts["full"].text.str.strip().ne("").all(), "Empty full-cohort text")
    # Use the already selected speech sets rather than creating a new split.
    parts = {p: ordered(original.loc[original.partition.eq(p)]) for p in HISTORICAL}
    parts["historical"] = ordered(original.loc[original.partition.isin(HISTORICAL)])

    parts.update({f"term8_{s}": ordered(cohorts[s]) for s in SCOPES})
    # Record which dataset every model uses.
    identity = {
        "original_signature": signature, "split_config": split_config,
        "cohort_signatures": {k: v["signature"] for k, v in manifest["cohorts"].items()},
        "partition_counts": {k: len(v) for k, v in parts.items()},
        "seed": SEED, "labels": LABELS,
    }
    return parts, identity

def scores(truth, prediction):
    """Calculate classification scores using the actual and predicted roles. If one actual role is missing, two-role macro and balanced scores are left blank."""
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    require(truth.ndim == prediction.ndim == 1 and len(truth) == len(prediction),
            "Prediction length/shape does not match labels")
    require(set(truth) <= set(LABELS) and set(prediction) <= set(LABELS),
            "Unknown role label")
    if len(truth) == 0:
        return dict.fromkeys(METRIC_NAMES)
    # Compare the true and predicted labels separately for Government and Opposition.
    report = classification_report(truth, prediction, labels=LABELS,
                                   output_dict=True, zero_division=0)
    # Two-role averages require examples of both actual roles.
    both = set(truth) == set(LABELS)
    # Accuracy is the share of speeches classified correctly. Balanced accuracy averages recall
    # for both roles.
    result = {"accuracy": float(np.mean(truth == prediction)),
              "balanced_accuracy": float(report["macro avg"]["recall"]) if both else None}
    for avg, prefix in [("macro avg", "macro"), ("weighted avg", "weighted")]:
        for metric, short in [("precision", "precision"), ("recall", "recall"), ("f1-score", "f1")]:
            result[f"{prefix}_{short}"] = (
                # Macro averages weight the two roles equally; weighted averages use their speech
                # counts.
                float(report[avg][metric]) if both or prefix == "weighted" else None
            )
    return result

def score_row(part, prediction, model, evaluation):
    # Add the model name, speech set and number of speeches in each role to the classification
    # scores.
    return {
        "model": model, "evaluation": evaluation, "fit_scope": FIT_SCOPE[evaluation],
        "n": len(part), "government_support": int(part.label.eq(LABELS[0]).sum()),
        "opposition_support": int(part.label.eq(LABELS[1]).sum()),
        **scores(part.label, prediction),
    }

def evaluate(part, prediction, folder, model, evaluation):
    """Save the predicted and actual labels for each speech, along with a confusion matrix and scores."""
    folder = Path(folder)
    prediction = np.asarray(prediction)
    row = score_row(part, prediction, model, evaluation)
    # Keep speech information with predictions for later analysis, not as model input.
    cols = [c for c in ("speech_id", "text_hash", "party_id", "party_exposure", "date")
            if c in part.columns]
    audit = part[cols].reset_index(drop=True).copy()
    # Store the correct role next to the predicted role.
    audit["true_label"] = part.label.to_numpy()
    audit["predicted_label"] = prediction
    audit.to_csv(folder / f"{evaluation}_predictions.csv", index=False)
    # Rows are actual roles and columns are predicted roles.
    cm = (confusion_matrix(part.label, prediction, labels=LABELS) if len(part)
          else np.zeros((len(LABELS), len(LABELS)), dtype=int))
    pd.DataFrame(cm, index=LABELS, columns=LABELS).rename_axis("true_label").to_csv(
        folder / f"{evaluation}_confusion_matrix.csv")
    if len(part):
        report = pd.DataFrame(classification_report(
            part.label, prediction, labels=LABELS, output_dict=True, zero_division=0
        )).T.reindex([*LABELS, "macro avg", "weighted avg"])
        if part.label.nunique() != 2:
            report.loc["macro avg", ["precision", "recall", "f1-score"]] = np.nan
    else:
        report = pd.DataFrame(index=[*LABELS, "macro avg", "weighted avg"],
                              columns=["precision", "recall", "f1-score", "support"])
        report["support"] = 0
    report.rename_axis("role").to_csv(folder / f"{evaluation}_classification_report.csv")
    write_json(folder / f"{evaluation}_scores.json", row)
    return row

def align_predictions(source, prediction, target):
    """Match predictions to the requested speeches using speech IDs rather than relying on their row order."""
    require(source.speech_id.is_unique and target.speech_id.is_unique, "Duplicate IDs")
    require(len(source) == len(prediction), "Prediction count mismatch")
    # Link each prediction to the speech ID.
    lookup = pd.Series(np.asarray(prediction), index=source.speech_id)
    labels = source.set_index("speech_id").label
    require(target.speech_id.isin(lookup.index).all(), "Evaluation is not a source subset")
    require(np.array_equal(labels.loc[target.speech_id].to_numpy(), target.label.to_numpy()),
            "Cohort labels do not match full-cohort labels")
    return lookup.loc[target.speech_id].to_numpy()

def evaluate_chronological(parts, full_prediction, folder, model):
    """Calculate scores for the full, restricted and unseen-party chronological test samples using the same predictions."""
    full = parts["term8_full"]
    rows = []
    for scope in SCOPES:
        key = f"term8_{scope}"
        part = parts[key]
        # Use the already predicted labels for speeches in each smaller sample.
        pred = align_predictions(full, full_prediction, part)
        rows.append(evaluate(part, pred, folder, model, key))
    # Also calculate scores separately for each party.
    party_rows = []
    audit = full.assign(predicted_label=full_prediction)
    for (party, exposure), group in audit.groupby(["party_id", "party_exposure"]):
        party_rows.append({"party_id": party, "party_exposure": exposure,
                           **score_row(group, group.predicted_label, model, "term8_full")})
    pd.DataFrame(party_rows).to_csv(Path(folder) / "term8_party_metrics.csv", index=False)
    return rows

def begin_run(root, model, identity, settings):
    """Create a separate results folder and record the dataset and model settings. This protects results from earlier experiments."""
    path = Path(root) / MODEL_DIRS[model]
    # Protect previous model results from accidental replacement.
    if path.exists():
        raise FileExistsError(
            f"Model run already exists: {path}. Preserve existing results; "
            "archive this model-specific directory if deliberately rerunning it, "
            "or select a new shared THESIS_RUN_ID for a new experiment."
        )
    path.mkdir(parents=True, exist_ok=False)
    # Record the dataset and model settings before model fitting begins.
    write_json(path / "run_manifest.json", {
        "model": model, "dataset": identity, "settings": settings,
        "software": software_versions(), "status": "in_progress",
        "code_sha256": {name: sha_file(Path(__file__).parent / name)
                        for name in ("modelling_utils.py", "transformer_utils.py",
                                     "chronological_utils.py", "shared.py", "annotation_utils.py")
                        if (Path(__file__).parent / name).is_file()},
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "term8_extension": "Additional evaluation after original restricted results",
    })
    return path

def finish_run(folder, rows, model_details=None):
    """Combine the saved scores once all required evaluations have been completed."""
    folder = Path(folder)
    manifest = read_json(folder / "run_manifest.json")
    require({r["evaluation"] for r in rows} == set(EVALUATIONS)
            and len(rows) == len(EVALUATIONS), "Incomplete evaluation set")
    require(all(r["model"] == manifest["model"] for r in rows), "Wrong model")
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)
    manifest.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
                    details=model_details or {})
    write_json(folder / "run_manifest.json", manifest)
    return pd.DataFrame(rows)

def save_fit_ids(folder, name, part):
    # Save the IDs of the speeches used to train the model.
    part[["speech_id", "text_hash", "label", "partition"]].to_csv(
        Path(folder) / f"{name}_fit_ids.csv", index=False)

def run_svm(parts, identity, root, *, lemmatised=False, lemma_provenance=None):
    """Train and evaluate a linear SVM using TF-IDF weights for original word forms or lemmas."""
    model_name = "TF-IDF + SVM (lemmas)" if lemmatised else "TF-IDF + SVM (surface)"
    column = "lemma_text" if lemmatised else "text"
    # Represent speeches by TF-IDF weights for single words and pairs of consecutive words.
    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents=None, stop_words=None, ngram_range=(1, 2),
        min_df=5, max_features=200_000, sublinear_tf=True, dtype=np.float32,
        **({"tokenizer": str.split, "token_pattern": None} if lemmatised else {}),
    )
    settings = {
        "representation": column, "tfidf": vectorizer.get_params(),
        "C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"],
        "svm": {"dual": "auto", "max_iter": 10000, "random_state": SEED},
        "selection": "max validation macro_f1; first configuration wins ties",
        "annotation": lemma_provenance,
    }
    folder = begin_run(root, model_name, identity, settings)
    train, validation, test = (parts[name] for name in HISTORICAL)
    # Learn the vocabulary and word weights only from training speeches.
    X = vectorizer.fit_transform(train[column])
    # Represent validation speeches using the vocabulary and weights already learned.
    V = vectorizer.transform(validation[column])
    search, best, best_score = [], None, -1.0
    # Compare equal class weights with weights that give greater importance to the less frequent
    # role.
    for weight in [None, "balanced"]:
        # Compare three strengths of the SVM's penalty for fitting errors.
        for C in [0.1, 1.0, 10.0]:
            classifier = LinearSVC(C=C, class_weight=weight, dual="auto",
                                   max_iter=10000, random_state=SEED)
            # Learn which TF-IDF features distinguish the two roles in training.
            classifier.fit(X, train.label)
            # Calculate how well this setting predicts the validation labels.
            result = scores(validation.label, classifier.predict(V))
            search.append({"C": C, "class_weight": str(weight), **result})
            # Keep the setting with the highest macro-F1. An equal score does not replace the
            # first setting.
            if result["macro_f1"] > best_score:
                best, best_score = classifier, result["macro_f1"]
    pd.DataFrame(search).to_csv(folder / "validation_search.csv", index=False)
    save_fit_ids(folder, "selected", train)
    validation[["speech_id"]].to_csv(folder / "selection_validation_ids.csv", index=False)
    # Save the selected vocabulary, weights and trained classifier.
    joblib.dump({"vectorizer": vectorizer, "classifier": best}, folder / "svm.joblib")
    rows = [evaluate(validation, best.predict(V), folder, model_name, "validation")]
    # Evaluate the selected model using the internal test set without fitting it again.
    rows.append(evaluate(test, best.predict(vectorizer.transform(test[column])),
                         folder, model_name, "test"))
    del X, V

    historical = parts["historical"]
    # Create new, unfitted model components with the selected settings.
    final_vectorizer, final_svm = clone(vectorizer), clone(best)
    # Train the new model using every historical speech.
    final_svm.fit(final_vectorizer.fit_transform(historical[column]), historical.label)
    save_fit_ids(folder, "refit", historical)
    joblib.dump({"vectorizer": final_vectorizer, "classifier": final_svm},
                folder / "svm_terms1_7_refit.joblib")
    # Predict full term 8 without learning from it.
    prediction = final_svm.predict(final_vectorizer.transform(parts["term8_full"][column]))
    rows.extend(evaluate_chronological(parts, prediction, folder, model_name))
    if lemmatised:
        lemma_overlap_audit(parts).to_csv(folder / "lemma_overlap_audit.csv", index=False)
    return finish_run(folder, rows, {"selected_C": best.C,
                      "selected_class_weight": best.class_weight,
                      "validation_macro_f1": best_score,
                      "train_vocabulary": len(vectorizer.vocabulary_),
                      "historical_vocabulary": len(final_vectorizer.vocabulary_)})

def run_baselines(parts, identity, root):
    """Calculate majority, stratified-random and party-majority predictions for comparison with the text models."""
    all_results = []
    for model, strategy in [("Majority", "most_frequent"),
                            ("Stratified random", "stratified"),
                            ("Party-majority (metadata only)", "party")]:
        folder = begin_run(root, model, identity, {"strategy": strategy, "seed": SEED,
                            "random_trials": 100 if strategy == "stratified" else 0})
        if strategy != "party":
            def predictor(fit, target, seed=SEED):
                # Predict using the overall role distribution rather than text.
                dummy = DummyClassifier(strategy=strategy, random_state=seed)
                dummy.fit(np.zeros((len(fit), 1)), fit.label)
                return dummy.predict(np.zeros((len(target), 1)))
        else:
            def predictor(fit, target, seed=SEED):
                # Count each party's government and opposition speeches in its data used for training.
                counts = pd.crosstab(fit.party_id, fit.label).reindex(columns=LABELS, fill_value=0)
                # Predict the more frequent role for each party.
                majority = counts.idxmax(axis=1)
                # Predict the overall most frequent role if a party is unseen.
                fallback = fit.label.value_counts().reindex(LABELS, fill_value=0).idxmax()
                return target.party_id.map(majority).fillna(fallback).to_numpy()
        train, historical = parts["train"], parts["historical"]
        save_fit_ids(folder, "selected", train)
        save_fit_ids(folder, "refit", historical)
        rows = [evaluate(parts[name], predictor(train, parts[name]), folder, model, name)
                for name in ("validation", "test")]
        full = parts["term8_full"]
        rows.extend(evaluate_chronological(parts, predictor(historical, full), folder, model))
        if strategy == "stratified":
            trials = []
            # Repeat random guessing 100 times to measure how much the scores vary by chance.
            for seed in range(100):
                for name in ("validation", "test"):
                    part = parts[name]
                    trials.append({"seed": seed, **score_row(part, predictor(train, part, seed),
                                                           model, name)})
                full_prediction = predictor(historical, full, seed)
                for scope in SCOPES:
                    key = f"term8_{scope}"
                    part = parts[key]
                    trials.append({"seed": seed, **score_row(part, align_predictions(
                        full, full_prediction, part), model, key)})
            trial_table = pd.DataFrame(trials)
            trial_table.to_csv(folder / "chance_100_seeds.csv", index=False)
            trial_table.groupby("evaluation")[list(METRIC_NAMES)].agg(["mean", "std"]).to_csv(
                folder / "chance_summary.csv")
            expected = []
            for name in EVALUATIONS:
                fit = historical if name.startswith("term8_") else train
                target = parts[name]
                # Use the fitting and evaluation role proportions to calculate expected accuracy
                # under random guessing.
                p = fit.label.value_counts(normalize=True).reindex(LABELS, fill_value=0)
                q = target.label.value_counts(normalize=True).reindex(LABELS, fill_value=0)
                expected.append({"evaluation": name, "expected_accuracy":
                                 float((p * q).sum()) if len(target) else None})
            pd.DataFrame(expected).to_csv(folder / "chance_expected_accuracy.csv", index=False)
        all_results.append(finish_run(folder, rows))
    return pd.concat(all_results, ignore_index=True)

def lemma_overlap_audit(parts):
    """Count evaluation speeches that become identical to fitting speeches after lemmatization. Keep the original speech sets unchanged."""
    def hashes(part):
        return part.lemma_text.str.lower().map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    rows = []
    for fit, evaluation in [("train", "validation"), ("train", "test"),
                            ("historical", "term8_full"), ("historical", "term8_restricted"),
                            ("historical", "term8_unseen")]:
        # Compare the base-word representations across fitting and evaluation speeches.
        fit_hashes, eval_hashes = hashes(parts[fit]), hashes(parts[evaluation])
        hit = eval_hashes.isin(fit_hashes)
        rows.append({"fit": fit, "evaluation": evaluation, "n": len(eval_hashes),
                     "matching_lemma_speeches": int(hit.sum()),
                     "matching_distinct_lemma_strings": int(eval_hashes[hit].nunique())})
    return pd.DataFrame(rows)

def load_cached_lemmas(parts, data_dir, cache_path, provenance_path, *, identity):
    """Read the saved Stanza lemmas for every selected speech and check that they cover the same dataset."""
    cache_path, provenance_path = Path(cache_path), Path(provenance_path)
    if not cache_path.is_file() or not provenance_path.is_file():
        raise FileNotFoundError(
            f"Missing annotation artefacts: {cache_path} or {provenance_path}. "
            "Complete notebook 02c first; this notebook never runs Stanza."
        )
    meta = read_json(provenance_path)
    require(meta.get("schema") == "sentence-words-v1" and meta.get("status") == "complete",
            "Complete 02c annotation manifest required")
    require(meta.get("dataset") == identity, "Annotation manifest belongs to a different dataset")
    model_id = meta.get("model_id", "")
    require(len(model_id) == 64 and all(c in "0123456789abcdef" for c in model_id),
            "Invalid or missing annotation model fingerprint")
    require(meta.get("split_sha256") == sha_file(Path(data_dir) / "shared_split_ids.csv"),
            "Annotation provenance belongs to another split file")
    train_signature = signature_for(parts["train"],
                                    ["speech_id", "text_hash", "label", "term", "party_id"])
    require(meta.get("training_signature") == train_signature,
            "Annotation provenance belongs to another training population")
    expected = pd.concat([parts["historical"], parts["term8_full"]], ignore_index=True)
    require(expected.speech_id.is_unique, "Historical and full Term 8 IDs overlap")
    # Find the different speech texts requiring annotations.
    required = sorted(set(expected.text_hash))
    lemmas = {}
    with closing(sqlite3.connect(cache_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        schema = {row[1] for row in db.execute("PRAGMA table_info(docs)")}
        require({"model", "hash", "data"} <= schema, "Unsupported annotation schema; expected 02b docs table")

        # Read annotations in groups to avoid large database queries.
        for start in range(0, len(required), 500):
            batch = required[start:start + 500]
            placeholders = ",".join("?" for _ in batch)
            query = f"SELECT hash, data FROM docs WHERE model=? AND hash IN ({placeholders})"
            for key, blob in db.execute(query, [model_id, *batch]):
                require(key not in lemmas, "Duplicate cached annotation")
                # Restore the saved word information from the compressed database entry.
                sentences = json.loads(zlib.decompress(blob))
                words = [word for sent in sentences for word in sent]
                require(bool(words) and all(len(w) == 4 and isinstance(w[1], str)
                            and w[1] and isinstance(w[2], str) and w[2] for w in words),
                        f"Invalid cached token annotation: {key}")
                # Join each word's base form in its original order, leaving out punctuation.
                lemma = " ".join(w[1] for w in words if w[2] != "PUNCT")
                require(bool(lemma.strip()), f"No non-punctuation lemmas: {key}")
                lemmas[key] = lemma
    coverage = {name: {"speeches": len(part),
                       "matched": int(part.text_hash.isin(lemmas).sum()),
                       "distinct_hashes": int(part.text_hash.nunique()),
                       "matched_distinct_hashes": int(part.loc[part.text_hash.isin(lemmas),
                                                             "text_hash"].nunique())}
                for name, part in parts.items()}
    if set(lemmas) != set(required):
        raise ValueError("Existing annotations do not cover the fixed evaluation splits. "
                         "No lemmatisation or partial evaluation was performed. Coverage: "
                         + json.dumps(coverage))
    # Attach the lemma text to the matching speech IDs without changing their labels or sets.
    annotated = {name: part.assign(lemma_text=part.text_hash.map(lemmas))
                 for name, part in parts.items()}
    require(all(part.lemma_text.notna().all() for part in annotated.values()),
            "Lemma alignment failed")
    digest = hashlib.sha256()
    for key in required:
        digest.update(json.dumps([key, lemmas[key]], ensure_ascii=False).encode() + b"\n")
    provenance = {"cache": str(cache_path), "annotation_manifest": str(provenance_path),
                  "annotation_manifest_sha256": sha_file(provenance_path), "model_id": model_id,
                  "training_signature": train_signature, "lemma_signature": digest.hexdigest(),
                  "coverage": coverage, "representation": "shared Stanza non-PUNCT lemmas"}
    return annotated, provenance

def collect_results(root, parts, identity):
    """Check saved predictions and scores against the fixed speech sets and combine the completed results without training again."""
    tables, statuses = [], []
    # Check every model that may have saved results.
    for model, directory in MODEL_DIRS.items():
        folder = Path(root) / directory
        manifest_path = folder / "run_manifest.json"
        if not manifest_path.exists():
            statuses.append({"model": model, "status": "missing"})
            continue
        manifest = read_json(manifest_path)
        require(manifest["model"] == model and manifest["dataset"] == identity,
                f"Run uses different data, seed or label order: {folder}")
        if manifest["status"] != "complete":
            statuses.append({"model": model, "status": "incomplete"})
            continue
        saved = pd.read_csv(folder / "metrics.csv")
        require(len(saved) == len(EVALUATIONS) and set(saved.evaluation) == set(EVALUATIONS),
                f"Incomplete metrics: {folder}")
        for key, fit in [("selected", parts["train"]), ("refit", parts["historical"])]:
            actual = pd.read_csv(folder / f"{key}_fit_ids.csv", dtype=str, keep_default_na=False)
            expected = fit[["speech_id", "text_hash", "label", "partition"]]
            pd.testing.assert_frame_equal(ordered(actual), ordered(expected))
        predictions, rows = {}, []
        for evaluation in EVALUATIONS:
            part = parts[evaluation]
            audit = pd.read_csv(folder / f"{evaluation}_predictions.csv", dtype=str, keep_default_na=False)
            require(audit.speech_id.is_unique and set(audit.speech_id) == set(part.speech_id),
                    f"Wrong evaluation IDs: {folder}/{evaluation}")
            aligned = part[["speech_id", "label", "text_hash"]].merge(
                audit[["speech_id", "true_label", "text_hash", "predicted_label"]],
                on="speech_id", validate="one_to_one", suffixes=("", "_audit"))
            require(aligned.label.eq(aligned.true_label).all()
                    and aligned.text_hash.eq(aligned.text_hash_audit).all(),
                    f"Evaluation identity changed: {folder}/{evaluation}")
            # Use saved predicted labels to calculate the scores again.
            pred = aligned.predicted_label.to_numpy()
            predictions[evaluation] = pred
            row = score_row(part, pred, model, evaluation)
            recorded = saved.loc[saved.evaluation.eq(evaluation)].iloc[0]
            for field, value in row.items():
                actual = recorded[field]
                if value is None:
                    require(pd.isna(actual), f"Invalid missing metric: {field}")
                elif isinstance(value, (int, float)):
                    require(np.isclose(actual, value, rtol=1e-10, atol=1e-12),
                            f"Metric mismatch: {folder}/{evaluation}/{field}")
                else:
                    require(actual == value, f"Metadata mismatch: {field}")
            rows.append(row)
        for scope in ("restricted", "unseen"):
            key = f"term8_{scope}"
            require(np.array_equal(predictions[key], align_predictions(
                parts["term8_full"], predictions["term8_full"], parts[key])),
                f"Inconsistent nested cohort predictions: {folder}")
        tables.append(pd.DataFrame(rows))
        statuses.append({"model": model, "status": "complete"})
    comparison = (pd.concat(tables, ignore_index=True) if tables else
                  pd.DataFrame(columns=["model", "evaluation", "fit_scope", "n",
                                        "government_support", "opposition_support", *METRIC_NAMES]))
    return comparison, pd.DataFrame(statuses)

def compare_restricted_reference(root, parts, reference_paths):
    """Compare predictions from two experiments on the same restricted term 8 speeches. Count how many predicted labels agree."""
    target = parts["term8_restricted"]
    rows = []
    for model, path in reference_paths.items():
        require(model in MODEL_DIRS, f"Unknown reference model: {model}")
        current_path = Path(root) / MODEL_DIRS[model] / "term8_restricted_predictions.csv"
        reference = pd.read_csv(path, dtype=str, keep_default_na=False)
        current = pd.read_csv(current_path, dtype=str, keep_default_na=False)
        for table in (reference, current):
            require({"speech_id", "predicted_label"} <= set(table.columns),
                    "Reference predictions require speech_id and predicted_label")
            require(table.speech_id.is_unique and set(table.speech_id) == set(target.speech_id),
                    f"Restricted prediction IDs differ for {model}")
            require(table.predicted_label.isin(LABELS).all(), "Unknown reference label")
            if "true_label" in table:
                require(np.array_equal(table.set_index("speech_id").loc[target.speech_id, "true_label"],
                                       target.label), f"Reference labels differ for {model}")
        old = reference.set_index("speech_id").loc[target.speech_id, "predicted_label"].to_numpy()
        new = current.set_index("speech_id").loc[target.speech_id, "predicted_label"].to_numpy()
        matches = int(np.sum(old == new))
        rows.append({"model": model, "reference": str(path), "n": len(target),
                     "matches": matches, "exact": matches == len(target)})
    return pd.DataFrame(rows, columns=["model", "reference", "n", "matches", "exact"])
