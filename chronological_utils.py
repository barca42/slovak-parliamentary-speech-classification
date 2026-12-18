"""Checks that the later test samples match the dataset prepared in notebook 01."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROLES = ["Government", "Opposition"]
KEY = ["speech_id", "text_hash", "label", "party_id", "party_exposure"]
# File names for the full chronological sample and its separate party groups.
COHORTS = {"full": "term8_full.csv.gz", "restricted": "term8_restricted.csv.gz",
           "seen": "term8_seen_parties.csv.gz", "unseen": "term8_unseen_parties.csv.gz"}

def sha_text(s):
    # Calculate a short code from the cleaned speech text. Identical texts have the same code.
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def signature_for(table, columns):
    # Calculate a code from the selected columns of the dataset. Sorting by speech ID makes the
    # code independent of the order of the rows.
    return sha_text(table.sort_values("speech_id")[columns].to_csv(index=False))

def load_original(data_dir="outputs"):
    # Read the saved text, other speech information and set assignments, and check that all three
    # tables refer to the same speeches.
    p = Path(data_dir)
    opts = dict(dtype=str, keep_default_na=False)
    # Load the separate speech tables.
    text = pd.read_csv(p / "model_text.tsv.gz", sep="\t", **opts)
    meta = pd.read_csv(p / "sample_metadata.tsv.gz", sep="\t", **opts)
    split = pd.read_csv(p / "shared_split_ids.csv", **opts)
    for table in (text, meta, split):
        assert table.speech_id.is_unique and table.speech_id.ne("").all()
    assert set(text.speech_id) == set(meta.speech_id) == set(split.speech_id)
    # Match speech text and other information by speech ID.
    original = text.merge(meta, on="speech_id", validate="one_to_one").merge(split, on="speech_id", validate="one_to_one")
    assert original.text.map(sha_text).eq(original.text_hash).all()
    # Calculate an identifying code for the original selected dataset.
    sig = signature_for(original, ["speech_id", "text_hash", "label", "partition"])
    assert sig == json.loads((p / "shared_split_config.json").read_text(encoding="utf-8"))["signature"], "Original dataset signature mismatch"
    assert original.label.isin(ROLES).all()
    assert original.partition.isin(["train", "validation", "test", "term8"]).all()
    assert original.term.eq("8").eq(original.partition.eq("term8")).all()
    assert original.loc[original.partition.ne("term8"), "term"].isin(list("1234567")).all()
    return original, sig

def load_chronological(data_dir="outputs", original=None, original_signature=None):
    # Read the saved term 8 samples. Check that their speech IDs, labels, dates and party groups
    # agree with the historical data and saved selection.
    p = Path(data_dir)
    if original is None or original_signature is None:
        original, original_signature = load_original(p)
    # Read the record describing the saved term 8 samples.
    manifest = json.loads((p / "term8_extension_manifest.json").read_text(encoding="utf-8"))
    assert manifest["original_signature"] == original_signature, "Additional term 8 data does not belong to this original split"
    cohorts = {}
    # Check each term 8 sample against its saved record.
    for scope, filename in COHORTS.items():
        part = pd.read_csv(p / filename, dtype=str, keep_default_na=False)
        assert part.speech_id.is_unique and part.speech_id.ne("").all()
        assert part.term.eq("8").all() and part.label.isin(ROLES).all()
        assert part.party_id.ne("").all() and pd.to_numeric(part.words, errors="raise").ge(15).all()
        assert part.text.map(sha_text).eq(part.text_hash).all()
        assert manifest["cohorts"][scope]["signature"] == signature_for(part, KEY), f"Changed {scope} identity/labels"
        assert manifest["cohorts"][scope]["speeches"] == len(part)
        assert manifest["cohorts"][scope]["file_sha256"] == hashlib.sha256((p / filename).read_bytes()).hexdigest(), f"Changed {scope} file"
        cohorts[scope] = part
    # Use historical parties to decide whether a term 8 party is seen or unseen.
    historical = original.loc[original.partition.ne("term8")]
    legacy = original.loc[original.partition.eq("term8")]
    full = cohorts["full"]
    # Check that no identical cleaned text occurs in both periods.
    assert not full.text_hash.isin(historical.text_hash).any(), "Exact text overlaps historical pool"
    assert not full.speech_id.isin(historical.speech_id).any()
    assert pd.to_datetime(historical.date).max() < pd.to_datetime(full.date).min()
    # Identify term 8 speeches delivered by parties in the historical sample.
    expected = full.party_id.isin(historical.party_id)
    assert full.party_exposure.eq("seen").eq(expected).all()
    assert full.party_exposure.isin(["seen", "unseen"]).all()
    # Check that the saved seen and unseen samples contain exactly the expected speeches.
    for scope, subset in [("seen", full.loc[expected]), ("unseen", full.loc[~expected])]:
        pd.testing.assert_frame_equal(cohorts[scope].sort_values("speech_id").reset_index(drop=True), subset.sort_values("speech_id").reset_index(drop=True))

    cols = ["speech_id", "text", "text_hash", "label", "party_id"]
    pd.testing.assert_frame_equal(cohorts["restricted"][cols].sort_values("speech_id").reset_index(drop=True), legacy[cols].sort_values("speech_id").reset_index(drop=True))
    pd.testing.assert_frame_equal(cohorts["restricted"].sort_values("speech_id").reset_index(drop=True), cohorts["seen"].sort_values("speech_id").reset_index(drop=True))
    return cohorts, manifest
