"""Functions for preparing transformer inputs, fine-tuning, saving training progress and evaluating the models."""
import gc
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)

from modelling_utils import (LABELS, SEED, MODEL_DIRS, EVALUATIONS, begin_run, evaluate,
                             evaluate_chronological, finish_run, require, read_json,
                             save_fit_ids, scores, software_versions, write_json)

# Pretrained models used for Government and Opposition classification.
MODELS = {"SlovakBERT": "gerulata/slovakbert",
          "XLM-R_base": "FacebookAI/xlm-roberta-base"}
# Limit each speech to 512 tokens, including special tokens.
MAX_LENGTH = 512
# One epoch is one pass through the speeches used for training.
DEVELOPMENT_EPOCHS = 5
REFIT_EPOCHS = 4
# Process eight speeches together during training.
TRAIN_BATCH = 8
# Process four speeches together during evaluation to reduce memory use.
EVAL_BATCH = 16
# Combine gradients from eight batches before each model update: 8 × 8 = 64 speeches.
GRAD_ACCUM = 8
# Control the size of model weight updates.
LEARNING_RATE = 2e-5
# Save GPU memory by recalculating some intermediate values during learning.
GRADIENT_CHECKPOINTING = True
# Save the training state every 500 model updates.
CHECKPOINT_STEPS = 500
CHECKPOINT_LIMIT = 2
RESUME_PROTOCOL = "transformer-stage-checkpoints-v1"
# Represent Government and Opposition as numbers for the model.
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = dict(enumerate(LABELS))

def atomic_json(path, data):
    # Save a complete record through a temporary file so an interruption does not leave a partly
    # written file.
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False, default=str)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

def canonical(value):
    # Put saved settings into a consistent text format so they can be compared.
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)

def check_device():
    # Check which GPU is available and that training uses one GPU, as assumed by the batch
    # settings.
    require(torch.cuda.is_available(), "Transformer training requires CUDA")
    require(torch.cuda.device_count() == 1, "The batch settings assume one visible GPU")
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name} | VRAM: {gpu.total_memory / 2**30:.2f} GiB | CUDA: {torch.version.cuda}")

def native_bf16():

    # Check whether the GPU supports the BF16 number format. Using fewer bits can reduce memory
    # use.
    return torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()

def make_dataset(part, tokenizer, *, labelled=False):
    # Convert speech text into the model's token IDs and cut the input to the chosen maximum
    # length.
    data = {"text": part.text.tolist()}
    # Include the role labels only when needed for model fitting or validation.
    if labelled:
        data["labels"] = part.label.map(LABEL2ID).astype(int).tolist()
    return Dataset.from_dict(data).map(
        # Convert text to token IDs and remove tokens beyond the maximum length.
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH),
        batched=True, remove_columns=["text"],
    )

def decode(logits):
    # Choose the role with the larger model output score and convert it back to its name.
    if isinstance(logits, tuple):
        logits = logits[0]
    return np.asarray(LABELS)[np.asarray(logits).argmax(axis=-1)]

def score_fn(output):
    # Calculate classification scores from a transformer's predictions and the actual roles.
    return scores(np.asarray(LABELS)[output.label_ids], decode(output.predictions))

def fresh_model(repo, revision):
    # Load a new copy of the pretrained transformer and add a classifier with two output classes.
    return AutoModelForSequenceClassification.from_pretrained(
        repo, revision=revision, num_labels=len(LABELS),
        id2label=ID2LABEL, label2id=LABEL2ID,
    )

def training_arguments(folder, *, development):
    # Set the batch size, learning rate, number of training epochs, validation and checkpoint
    # settings.
    bf16 = native_bf16()
    return TrainingArguments(
        output_dir=str(folder), learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH, per_device_eval_batch_size=EVAL_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        # Use five epochs during development and four for the historical refit.
        num_train_epochs=DEVELOPMENT_EPOCHS if development else REFIT_EPOCHS,
        # Check validation performance at the end of each development epoch.
        eval_strategy="epoch" if development else "no", save_strategy="epoch",
        # Keep the development epoch that gives the highest validation macro-F1.
        load_best_model_at_end=development,
        metric_for_best_model="macro_f1" if development else None,
        greater_is_better=True if development else None,
        # Limit the number of saved training points to control storage use.
        save_total_limit=CHECKPOINT_LIMIT, save_only_model=False,
        logging_steps=100, report_to="none",
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        gradient_checkpointing_kwargs={"use_reentrant": False} if GRADIENT_CHECKPOINTING else None,
        seed=SEED, data_seed=SEED, fp16=not bf16, bf16=bf16,
    )

def release_gpu():
    # Release unused memory after training or evaluation.
    gc.collect()
    torch.cuda.empty_cache()

def nonempty(path):
    # Check whether a required saved file exists and is not empty.
    return path.is_file() and path.stat().st_size > 0

def has_weights(folder):
    # Check for a file containing the trained model's weights.
    return any(nonempty(folder / name) for name in ("model.safetensors", "pytorch_model.bin"))

def checkpoint_state(folder, *, fp16, require_marker=True):
    """Check that a saved training point contains the model weights and the other information needed to continue training."""
    folder = Path(folder)
    try:
        step = int(folder.name.removeprefix("checkpoint-"))
        # Continuing training requires more than the model weights: it also needs saved training
        # progress.
        names = ["trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                 "training_args.bin", "config.json"]
        # Include the extra state used when training with FP16.
        if fp16:
            names.append("scaler.pt")
        if not has_weights(folder) or not all(nonempty(folder / name) for name in names):
            return None
        state = read_json(folder / "trainer_state.json")
        if state.get("global_step") != step:
            return None
        # Only accept a training save that is marked as complete.
        if require_marker:
            marker = read_json(folder / "checkpoint_complete.json")
            if marker.get("global_step") != step or marker.get("protocol") != RESUME_PROTOCOL:
                return None
        best = state.get("best_model_checkpoint")
        if best and not has_weights(folder.parent / Path(best).name):
            return None
        return state
    except (OSError, ValueError, TypeError, KeyError):
        return None

class PeriodicCheckpoint(TrainerCallback):
    """Save training progress at regular intervals without adding extra validation steps."""

    def on_step_end(self, args, state, control, **kwargs):
        epoch = state.epoch
        epoch_boundary = epoch is not None and math.isclose(epoch, round(epoch), abs_tol=1e-8)
        if (state.global_step > 0 and state.global_step % CHECKPOINT_STEPS == 0
                and not epoch_boundary and state.global_step < state.max_steps):
            # Save progress during an epoch without evaluating the validation set again.
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        if args.should_save:
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            require(checkpoint_state(folder, fp16=args.fp16, require_marker=False) is not None,
                    f"Checkpoint is missing required training state: {folder}")
            atomic_json(folder / "checkpoint_complete.json", {
                "protocol": RESUME_PROTOCOL, "global_step": state.global_step,
                "epoch": state.epoch,
            })
        return control

def latest_checkpoint(folder, *, fp16):
    """Find the latest complete saved training point and keep unfinished saves separate."""
    folder = Path(folder)
    valid = []
    for checkpoint in folder.glob("checkpoint-*"):
        if not checkpoint.is_dir() or not checkpoint.name[11:].isdigit():
            continue
        # Check each saved training point before choosing one.
        state = checkpoint_state(checkpoint, fp16=fp16)
        if state is not None:
            valid.append((state["global_step"], checkpoint, state))
        else:
            suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            # Keep any incomplete save separate rather than using it to continue training.
            backup = checkpoint.with_name(f"interrupted-{checkpoint.name}-{suffix}")
            checkpoint.rename(backup)
            print(f"Incomplete checkpoint preserved: {backup.name}")
    if not valid:
        return None, None
    _, checkpoint, state = max(valid, key=lambda item: item[0])
    return checkpoint, state

def resolve_revision(repo, requested_revision):
    # Identify the exact pretrained model version so both training stages use the same starting
    # model.
    config = AutoConfig.from_pretrained(repo, revision=requested_revision)
    revision = getattr(config, "_commit_hash", None)
    if revision is None:
        require(len(requested_revision) == 40 and all(c in "0123456789abcdef"
                for c in requested_revision), "Could not resolve a pretrained commit; specify its SHA")
        revision = requested_revision
    return revision

def run_settings(repo, requested_revision, revision):
    # Record the model, training settings, GPU and number format used in the experiment.
    return {
        "resume_protocol": RESUME_PROTOCOL,
        "pretrained_model": repo, "requested_revision": requested_revision,
        "resolved_revision": revision, "seed": SEED, "label2id": LABEL2ID,
        "max_length": MAX_LENGTH, "development_epochs": DEVELOPMENT_EPOCHS,
        "historical_refit_epochs": REFIT_EPOCHS, "training_batch_size": TRAIN_BATCH,
        "eval_batch_size": EVAL_BATCH, "gradient_accumulation": GRAD_ACCUM,
        "effective_training_batch_size": TRAIN_BATCH * GRAD_ACCUM,
        "gradient_checkpointing": GRADIENT_CHECKPOINTING,
        "checkpoint_every_optimizer_steps": CHECKPOINT_STEPS,
        "checkpoint_limit": CHECKPOINT_LIMIT,
        "learning_rate": LEARNING_RATE, "selection": "maximum validation macro_f1 by epoch",
        "class_weight": None, "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda, "mixed_precision": "bf16" if native_bf16() else "fp16",
        "heldout_inference_precision": "fp32",
    }

def open_run(root, name, identity, requested_revision):
    """Create a results folder or check that an existing one uses the same model, data and settings."""
    folder = Path(root) / MODEL_DIRS[name]
    repo = MODELS[name]
    if not folder.exists():
        revision = resolve_revision(repo, requested_revision)
        settings = run_settings(repo, requested_revision, revision)
        return begin_run(root, name, identity, settings), revision, None
    manifest = read_json(folder / "run_manifest.json")
    require(manifest.get("model") == name and canonical(manifest.get("dataset")) == canonical(identity),
            f"Existing run belongs to different data/model: {folder}")
    old_settings = manifest.get("settings", {})
    revision = old_settings.get("resolved_revision")
    require(isinstance(revision, str) and len(revision) == 40,
            f"Existing run is missing its resolved model revision: {folder}")
    require(canonical(old_settings) == canonical(run_settings(repo, requested_revision, revision)),
            f"Existing run settings differ: {folder}. Keep the original run intact; "
            "archive that model folder or use a new THESIS_RUN_ID for a new configuration.")
    require(manifest.get("status") in ("complete", "in_progress"), f"Unknown run status: {folder}")
    # Use the existing scores if training and evaluation were already completed.
    if manifest["status"] == "complete":
        saved = pd.read_csv(folder / "metrics.csv")
        require(len(saved) == len(EVALUATIONS) and set(saved.evaluation) == set(EVALUATIONS)
                and saved.model.eq(name).all(), f"Completed run metrics are inconsistent: {folder}")
        print(f"{name}: complete — reusing saved metrics")
        return folder, revision, saved
    current = software_versions()
    packages = ("python", "torch", "transformers", "datasets", "accelerate", "tokenizers", "numpy")
    require(all(manifest.get("software", {}).get(p) == current.get(p) for p in packages),
            f"Software versions changed since training began: {folder}. "
            "Restore the original versions or start a separate run.")
    return folder, revision, None

def predict_saved(model_dir, parts):
    """Load a trained model and predict the roles of the supplied speeches without updating model weights."""
    # Use the tokenizer saved with this trained model.
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    # Load the trained weights for evaluation, without fine-tuning them.
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    require(model.config.id2label == ID2LABEL and model.config.label2id == LABEL2ID,
            "Saved transformer role mapping differs from the shared mapping")
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=str(Path(model_dir).parent / "inference"),
                               per_device_eval_batch_size=EVAL_BATCH, report_to="none",
                               seed=SEED, data_seed=SEED),
        processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
    )
    predictions = {name: decode(trainer.predict(make_dataset(part, tokenizer)).predictions)
                   for name, part in parts.items()}
    del trainer, model, tokenizer
    release_gpu()
    return predictions

def verify_stage(folder, model_dir, *, development):
    """Check that a finished training stage has the necessary saved model, tokenizer and training records."""
    marker_path = folder / "stage_complete.json"
    if not marker_path.is_file():
        return None
    marker = read_json(marker_path)
    require(marker.get("protocol") == RESUME_PROTOCOL and has_weights(model_dir)
            and nonempty(model_dir / "config.json")
            and nonempty(model_dir / "tokenizer_config.json")
            and nonempty(folder / "training_log.csv")
            and nonempty(folder / "training_args.json"), f"Incomplete stage artefacts: {folder}")
    if development:
        require(nonempty(folder.parent / "validation_scores.json"), "Validation scores missing")
    return marker

def fit_stage(name, repo, revision, folder, fitting, *, validation=None):
    """Fine-tune a transformer for the development stage or the historical refit. Use validation scores to select an epoch only during development."""
    # Only the development stage has a validation set.
    development = validation is not None
    folder.mkdir(parents=True, exist_ok=True)
    model_dir = folder / ("selected_model" if development else "final_model")
    # Check whether this training stage has already finished.
    finished = verify_stage(folder, model_dir, development=development)
    if finished is not None:
        print(f"{name}: {folder.name} complete — skipping training")
        return model_dir, finished

    set_seed(SEED)
    args = training_arguments(folder, development=development)
    # Find the latest saved progress that can be used to continue training.
    checkpoint, previous_state = latest_checkpoint(folder, fp16=args.fp16)
    target_epochs = DEVELOPMENT_EPOCHS if development else REFIT_EPOCHS
    final_checkpoint = (previous_state is not None
                        and math.isclose(float(previous_state.get("epoch", -1)), target_epochs,
                                         abs_tol=1e-6)
                        and previous_state.get("global_step") == previous_state.get("max_steps"))
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    # Training may be finished even if saving the final model was interrupted.
    if final_checkpoint:

        best_path = previous_state.get("best_model_checkpoint")
        require(not development or bool(best_path), "Final development checkpoint lacks best model")
        source = folder / Path(best_path).name if development else checkpoint
        model = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True)
        print(f"{name}: {folder.name} finished training; restoring export from {source.name}")
    else:
        # Start with pretrained weights if a completed model is not available.
        model = fresh_model(repo, revision)
        if checkpoint is None:
            print(f"{name}: starting {folder.name} from pretrained weights")
        else:
            print(f"{name}: resuming {folder.name} at optimizer step {previous_state['global_step']} "
                  f"(epoch {previous_state['epoch']:.3f})")

    trainer = Trainer(
        model=model, args=args,
        # Training uses the supplied fitting set and never the chronological test data.
        train_dataset=None if final_checkpoint else make_dataset(fitting, tokenizer, labelled=True),
        # Only development uses validation speeches and labels.
        eval_dataset=make_dataset(validation, tokenizer, labelled=True) if development else None,
        processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=score_fn if development else None,
        callbacks=[PeriodicCheckpoint()],
    )
    # Training may be finished even if saving the final model was interrupted.
    if final_checkpoint:
        history = pd.DataFrame(previous_state["log_history"])
        actual_epochs = float(previous_state["epoch"])
    else:
        # Continue from saved progress if available; otherwise train from the start.
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        history = pd.DataFrame(trainer.state.log_history)
        actual_epochs = float(trainer.state.epoch)
    require(np.isclose(actual_epochs, target_epochs), f"{folder.name} has not completed {target_epochs} epochs")
    history.to_csv(folder / "training_log.csv", index=False)
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(model_dir)
    write_json(folder / "training_args.json", args.to_dict())
    marker = {"protocol": RESUME_PROTOCOL, "actual_epochs": actual_epochs}
    if development:
        # Find the validation result after each development epoch.
        epochs = history.dropna(subset=["eval_macro_f1"])
        require(len(epochs) == DEVELOPMENT_EPOCHS, "Missing epoch-level validation results")
        # Record the epoch with the highest validation macro-F1.
        marker["best_epoch"] = float(epochs.loc[epochs.eval_macro_f1.idxmax(), "epoch"])
        # Use a sample of training speeches to estimate how often inputs exceed the token limit.
        probe = fitting.sample(n=min(2000, len(fitting)), random_state=SEED)
        lengths = [len(tokens) for tokens in tokenizer(
            probe.text.tolist(), truncation=False, verbose=False)["input_ids"]]
        marker["training_truncation_probe_size"] = len(probe)
        marker["training_truncation_fraction"] = float(np.mean(np.asarray(lengths) > MAX_LENGTH))
        evaluate(validation, decode(trainer.predict(
            make_dataset(validation, tokenizer, labelled=True)).predictions),
            folder.parent, name, "validation")
    atomic_json(folder / "stage_complete.json", marker)
    del trainer, model, tokenizer
    release_gpu()
    return model_dir, marker

def completed_evaluations(folder, model, names, marker_path):
    # Read evaluation results that were already saved and check that the required files are
    # present.
    marker = read_json(marker_path)
    require(marker.get("protocol") == RESUME_PROTOCOL and marker.get("evaluations") == list(names),
            f"Invalid evaluation completion marker: {marker_path}")
    rows = []
    for name in names:
        for suffix in ("predictions.csv", "confusion_matrix.csv", "classification_report.csv", "scores.json"):
            require(nonempty(folder / f"{name}_{suffix}"), f"Missing completed evaluation: {name}_{suffix}")
        row = read_json(folder / f"{name}_scores.json")
        require(row.get("evaluation") == name and row.get("model") == model,
                f"Invalid saved evaluation: {name}")
        rows.append(row)
    print(f"{model}: reusing completed evaluations: {', '.join(names)}")
    return rows

def run_transformer(name, parts, identity, root, *, requested_revision="main"):
    """Train and evaluate one transformer in two stages: development and a separate historical refit."""
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Transformer training requires exactly one visible CUDA GPU")
    folder, revision, saved = open_run(root, name, identity, requested_revision)
    if saved is not None:
        return saved
    repo = MODELS[name]
    train, validation, test = (parts[key] for key in ("train", "validation", "test"))
    historical = parts["historical"]
    save_fit_ids(folder, "selected", train)
    save_fit_ids(folder, "refit", historical)
    validation[["speech_id"]].to_csv(folder / "selection_validation_ids.csv", index=False)

    # Fit on the training set and select the best epoch using the validation set.
    selected_dir, development = fit_stage(name, repo, revision, folder / "development",
                                          train, validation=validation)
    rows = [read_json(folder / "validation_scores.json")]
    test_marker = folder / "internal_test_complete.json"
    if test_marker.is_file():
        rows.extend(completed_evaluations(folder, name, ("test",), test_marker))
    else:
        # Evaluate the selected development model on the internal test set.
        internal = predict_saved(selected_dir, {"test": test})["test"]
        rows.append(evaluate(test, internal, folder, name, "test"))
        atomic_json(test_marker, {"protocol": RESUME_PROTOCOL, "evaluations": ["test"]})

    # Fit a fresh model on all historical speeches for chronological evaluation.
    final_dir, refit = fit_stage(name, repo, revision, folder / "refit", historical)
    chronological_names = ("term8_full", "term8_restricted", "term8_unseen")
    chronological_marker = folder / "chronological_complete.json"
    if chronological_marker.is_file():
        rows.extend(completed_evaluations(folder, name, chronological_names, chronological_marker))
        require(nonempty(folder / "term8_party_metrics.csv"), "Party metrics missing")
    else:
        # Predict every speech in the full term 8 sample once.
        full = predict_saved(final_dir, {"full": parts["term8_full"]})["full"]
        # Reuse those predictions for the separate term 8 samples.
        rows.extend(evaluate_chronological(parts, full, folder, name))
        atomic_json(chronological_marker, {"protocol": RESUME_PROTOCOL,
                                         "evaluations": list(chronological_names)})
    return finish_run(folder, rows, {
        "best_epoch": development["best_epoch"], "refit_epochs_actual": refit["actual_epochs"],
        "training_truncation_probe_size": development["training_truncation_probe_size"],
        "training_truncation_fraction": development["training_truncation_fraction"],
    })
