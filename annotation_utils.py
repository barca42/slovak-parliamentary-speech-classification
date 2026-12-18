"""Slovak language analysis with Stanza and storage of its annotations."""
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from time import monotonic
import hashlib
import json
import os
import sqlite3
import zlib

import pandas as pd

# Location of the saved word annotations.
ANNOTATION_DIR = Path("training_feature_analysis")
LEGACY_DIR = Path("chapter6")
# The database holds the annotations instead of storing them separately for every notebook.
CACHE_NAME = "annotations.sqlite"
MANIFEST_NAME = "annotation_manifest.json"
SCHEMA = "sentence-words-v1"

def file_hash(path):
    # Calculate a code from a file's contents. This helps identify the exact Stanza language
    # files.
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def read_only(path):
    # Open the annotation database without allowing changes to it.
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=60)

def verify_schema(db):
    # Check that the database contains the columns needed to find and read the annotations.
    columns = {row[1] for row in db.execute("PRAGMA table_info(docs)")}
    if not {"model", "hash", "data"} <= columns:
        raise ValueError("Unsupported annotation cache: expected docs(model, hash, data).")

def canonical_cache(directory=ANNOTATION_DIR, legacy_directory=LEGACY_DIR):
    """Use a single location for the annotation database. Preserve existing annotations from the earlier location if they are available."""
    directory, legacy_directory = Path(directory), Path(legacy_directory)
    directory.mkdir(parents=True, exist_ok=True)
    target, legacy = directory / CACHE_NAME, legacy_directory / CACHE_NAME
    if not target.exists() and legacy.is_file() and target.resolve() != legacy.resolve():

        temporary = target.with_name(target.name + ".migration.tmp")
        temporary.unlink(missing_ok=True)
        try:
            with closing(read_only(legacy)) as src, closing(sqlite3.connect(temporary)) as dst:
                verify_schema(src)
                # Copy the existing completed annotations without changing the original database.
                src.backup(dst)
                verify_schema(dst)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Reused legacy cache via SQLite backup: {legacy} -> {target}", flush=True)
    return target, legacy

def annotation_model():
    # Load the Slovak Stanza language tool and identify its version and language files.
    import stanza
    import torch

    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    # Divide speeches into words, expand multiword tokens, identify grammatical categories and
    # find lemmas.
    nlp = stanza.Pipeline("sk", processors="tokenize,mwt,pos,lemma",
                          use_gpu=torch.cuda.is_available(),
                          download_method=stanza.DownloadMethod.REUSE_RESOURCES,
                          verbose=False)

    # Record the actual language files used to produce the annotations.
    model_files = {
        f"{p}.{k}": file_hash(v)
        for p, obj in nlp.processors.items()
        for k, v in obj.config.items()
        if k.endswith("_path") and isinstance(v, str) and Path(v).is_file()
    }
    if not model_files:
        raise RuntimeError("Could not identify loaded Stanza model files.")
    # Create an identifying code for this exact Stanza version and set of language files.
    model_id = hashlib.sha256(json.dumps(
        [SCHEMA, version("stanza"), model_files], sort_keys=True
    ).encode()).hexdigest()
    return nlp, model_id, model_files

def merge_legacy(db, legacy, cache, model_id, required):
    """Reuse missing annotations from the earlier database when they were produced using the same Stanza files."""
    if not legacy.is_file() or legacy.resolve() == cache.resolve():
        return 0
    ready = {row[0] for row in db.execute("SELECT hash FROM docs WHERE model=?", (model_id,))}
    # Find the speech texts that do not yet have an annotation.
    needed = set(required) - ready
    if not needed:
        return 0
    added = 0
    with closing(read_only(legacy)) as old:
        verify_schema(old)
        compatible = {row[0] for row in old.execute("SELECT hash FROM docs WHERE model=?", (model_id,))}
        missing = sorted(needed & compatible)
        # Read missing entries in groups to avoid loading all annotations at once.
        for start in range(0, len(missing), 500):
            batch = missing[start:start + 500]
            params = ",".join("?" for _ in batch)
            rows = old.execute(
                f"SELECT model, hash, data FROM docs WHERE model=? AND hash IN ({params})",
                [model_id, *batch],
            ).fetchall()
            # Save each successfully completed group of annotations together.
            with db:
                db.executemany("INSERT OR IGNORE INTO docs VALUES (?, ?, ?)", rows)
            added += len(rows)
    return added

def batches(rows, max_words=3000, max_docs=24):
    # Divide speeches into small groups to avoid processing too much text at once.
    batch, total = [], 0
    for row in rows.itertuples(index=False):
        if batch and (total + row.words > max_words or len(batch) >= max_docs):
            yield batch
            batch, total = [], 0
        batch.append(row)
        total += row.words
    if batch:
        yield batch

def annotation_rows(population, *, sort_by_hash=True):
    """Keep the text and word count needed by Stanza. Analyse identical speech texts only once."""
    # The language tool receives speech text, not the role label or party information.
    rows = population[["text_hash", "text", "words"]].copy()
    rows["words"] = pd.to_numeric(rows.words, errors="raise").astype(int)
    actual = rows.text.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    if not actual.eq(rows.text_hash).all() or not rows.words.ge(15).all():
        raise ValueError("Annotation inputs do not match the fixed cleaned speech records.")
    rows = rows.drop_duplicates("text_hash")
    # Keep the original text order for the linguistic analysis, or sort by hash for the other sets.
    if sort_by_hash:
        rows = rows.sort_values("text_hash")
    return rows.reset_index(drop=True)

def annotate_cached(population, *, directory=ANNOTATION_DIR, legacy_directory=LEGACY_DIR,
                    allow_new_model_namespace=False, required_cached=None, sort_by_hash=True):
    """Find speech texts with missing annotations and analyse only those texts with Stanza. Save the results after each group of speeches."""
    import torch

    rows = annotation_rows(population, sort_by_hash=sort_by_hash)
    required_cached = set() if required_cached is None else set(required_cached)
    cache, legacy = canonical_cache(directory, legacy_directory)
    nlp, model_id, model_files = annotation_model()
    required = set(rows.text_hash)
    with closing(sqlite3.connect(cache, timeout=60)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS docs (model TEXT, hash TEXT, data BLOB NOT NULL, PRIMARY KEY(model,hash))")
        verify_schema(db)
        imported = merge_legacy(db, legacy, cache, model_id, required)
        models = {row[0] for row in db.execute("SELECT DISTINCT model FROM docs")}
        ready = {row[0] for row in db.execute("SELECT hash FROM docs WHERE model=?", (model_id,))}
        if models and model_id not in models and not allow_new_model_namespace:
            raise RuntimeError(
                "The installed Stanza version/model files have a different fingerprint from "
                "the existing cache. Restore the original Stanza version and models to reuse "
                "annotations. Set allow_new_model_namespace=True only to intentionally build "
                "a separate compatible namespace, without deleting old annotations."
            )
        # Check that the earlier training annotations are present before adding evaluation
        # speeches.
        missing_training = required_cached - ready
        if missing_training:
            raise RuntimeError(
                f"{len(missing_training):,} required training transcript hashes are not "
                "cached under this model fingerprint. Complete 02b using the existing "
                "cache to fill only those missing training annotations, then rerun 02c. "
                "No new evaluation annotation was started."
            )
        # Only texts not already in the database need Stanza processing.
        pending = rows.loc[~rows.text_hash.isin(ready)]
        print(f"{len(rows)-len(pending):,}/{len(rows):,} distinct texts cached; "
              f"{len(pending):,} missing; {imported:,} imported from legacy cache. "
              f"Device: {nlp.device}", flush=True)
        started = last_log = monotonic()
        done_words = done_texts = 0
        total_words = int(pending.words.sum())
        for batch in batches(pending):
            # Analyse several speeches at the same time.
            docs = nlp.bulk_process([row.text for row in batch])
            if len(docs) != len(batch):
                raise RuntimeError("Stanza returned an incomplete batch.")
            # Save each successfully completed group of annotations together.
            with db:
                for row, doc in zip(batch, docs):
                    if doc.text != row.text:
                        raise RuntimeError("Stanza text alignment failed.")
                    # For each word, keep the original form, lemma, grammatical category and
                    # grammatical features.
                    data = [[[w.text, w.lemma, w.upos, w.feats or ""] for w in sent.words]
                            for sent in doc.sentences]
                    if not any(data) or any(not w[1] or not w[2] for sent in data for w in sent):
                        raise ValueError(f"Incomplete word annotations for {row.text_hash}.")
                    # Compress the annotations so they occupy less disk space.
                    blob = zlib.compress(json.dumps(
                        data, ensure_ascii=False, separators=(",", ":")
                    ).encode(), level=3)
                    db.execute("INSERT OR IGNORE INTO docs VALUES (?, ?, ?)",
                               (model_id, row.text_hash, blob))
            done_texts += len(batch)
            done_words += sum(row.words for row in batch)
            now = monotonic()
            if now-last_log >= 30 or done_texts == len(pending):
                # Estimate remaining time using the words processed so far.
                eta = (total_words-done_words)*(now-started)/max(done_words, 1)/3600
                print(f"{done_texts:,}/{len(pending):,} new texts · "
                      f"estimated {eta:.1f} hours remaining", flush=True)
                last_log = now
        final = {row[0] for row in db.execute("SELECT hash FROM docs WHERE model=?", (model_id,))}
        # Check that all required speech texts have annotations.
        if not required <= final:
            raise RuntimeError("Annotation cache coverage incomplete.")
    del nlp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "cache_path": cache, "model_id": model_id, "model_files": model_files,
        "distinct_texts": len(rows), "already_cached": len(rows)-len(pending),
        "annotated_now": len(pending), "imported_legacy": imported,
    }

def coverage_by_partition(parts, cache, model_id):
    """Count how many speeches and different speech texts have a saved annotation in each set."""
    with closing(read_only(cache)) as db:
        verify_schema(db)
        ready = {row[0] for row in db.execute("SELECT hash FROM docs WHERE model=?", (model_id,))}
    rows = []
    for name in ("train", "validation", "test", "historical", "term8_full",
                 "term8_restricted", "term8_unseen"):
        part = parts[name]
        # Find speeches with saved annotations for the matching Stanza model.
        hit = part.text_hash.isin(ready)
        total, matched = part.text_hash.nunique(), part.loc[hit, "text_hash"].nunique()
        rows.append({"partition": name, "speeches": len(part), "cached_speeches": int(hit.sum()),
                     "distinct_texts": total, "cached_distinct_texts": matched,
                     "missing_distinct_texts": total-matched})
    return pd.DataFrame(rows)

def publish_manifest(parts, identity, data_dir, result):
    """Save a record of the dataset, Stanza version and annotation coverage once every required speech is covered."""
    from chronological_utils import signature_for
    from modelling_utils import write_json

    cache = Path(result["cache_path"])
    coverage = coverage_by_partition(parts, cache, result["model_id"])
    if coverage.missing_distinct_texts.ne(0).any():
        raise RuntimeError("Cannot publish incomplete annotation coverage.")
    # Record which dataset and language files were used.
    manifest = {
        "schema": SCHEMA, "status": "complete", "dataset": identity,
        "model_id": result["model_id"], "model_files": result["model_files"],
        "stanza_version": version("stanza"),
        "split_sha256": file_hash(Path(data_dir) / "shared_split_ids.csv"),
        "training_signature": signature_for(parts["train"],
            ["speech_id", "text_hash", "label", "term", "party_id"]),
        "coverage": coverage.to_dict("records"),
        "distinct_texts": result["distinct_texts"],
        "annotation_run": {key: result[key] for key in
            ("already_cached", "annotated_now", "imported_legacy")},
    }
    out = cache.parent
    coverage.to_csv(out / "annotation_coverage.csv", index=False)
    temporary = out / (MANIFEST_NAME + ".tmp")
    write_json(temporary, manifest)
    temporary.replace(out / MANIFEST_NAME)
    return coverage
