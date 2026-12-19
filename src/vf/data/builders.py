"""Protocol/metadata parsers -> raw manifest rows (duration, sample rate and hash filled by integrity scan).

Each builder only reads files the user downloaded under their own access terms; nothing is fetched here.
Column layouts were checked against public documentation where possible; parsers are tolerant and fail
loudly on unexpected rows. Re-check on your downloaded copy (rule 10).
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from vf.config import REPO_ROOT
from vf.utils.logging import get_logger

log = get_logger(__name__)
_ATTACK = re.compile(r"^A\d{2,3}$")
FAMILY_FILE = REPO_ROOT / "configs" / "generator_families.yaml"


def load_families(key: str, path: Path = FAMILY_FILE) -> dict[str, dict[str, Any]]:
    with open(path) as fh:
        return yaml.safe_load(fh)[key]


def _row(audio_id: str, file_path: str, label: int, dataset: str, speaker: str, gen: str, family: str,
         language: str, attack: str, split: str, fold: str, license_id: str, **extra: Any) -> dict[str, Any]:
    return {"audio_id": audio_id, "file_path": file_path, "label": label, "dataset": dataset,
            "speaker_id": speaker, "generator_id": gen, "generator_family": family, "language": language,
            "duration": float("nan"), "sample_rate": 0, "attack_type": attack, "split": split, "fold": fold,
            "sha256_pcm": "", "preprocessing_version": "unprocessed", "license_id": license_id, **extra}


# ---------------------------------------------------------------- ASVspoof 2019 LA
LA19_PROTOCOLS = {"train": "ASVspoof2019.LA.cm.train.trn.txt", "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
                  "eval": "ASVspoof2019.LA.cm.eval.trl.txt"}
OFFICIAL_SPLIT = {"train": "train", "dev": "val", "eval": "test"}


def parse_la19_line(line: str) -> dict[str, str]:
    """`SPEAKER UTT - SYSTEM KEY`, e.g. `LA_0079 LA_T_1138215 - - bonafide` / `... - A01 spoof`."""
    parts = line.split()
    if len(parts) != 5 or parts[4] not in {"bonafide", "spoof"}:
        raise ValueError(f"unexpected LA 2019 protocol line: {line!r}")
    speaker, utt, _, system, key = parts
    if key == "spoof" and not _ATTACK.match(system):
        raise ValueError(f"spoof row without attack id: {line!r}")
    return {"speaker": speaker, "utt": utt, "system": system, "key": key}


def asvspoof2019_la(root: str | Path, protocol_dir: str | Path | None = None) -> pd.DataFrame:
    root = Path(root)
    protocol_dir = Path(protocol_dir) if protocol_dir else root / "ASVspoof2019_LA_cm_protocols"
    fam = load_families("asvspoof2019_la")
    rows = []
    for part, fname in LA19_PROTOCOLS.items():
        p = protocol_dir / fname
        if not p.exists():
            log.warning("missing protocol %s", p)
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = parse_la19_line(line)
            genuine = r["key"] == "bonafide"
            gen = "bonafide" if genuine else r["system"]
            if not genuine and not fam[gen]["verified"]:
                log.warning("generator %s family mapping is unverified (configs/generator_families.yaml)", gen)
            rows.append(_row(
                r["utt"], f"ASVspoof2019_LA_{part}/flac/{r['utt']}.flac", 0 if genuine else 1, "asvspoof2019_la",
                r["speaker"], gen, "bonafide" if genuine else fam[gen]["family"], "en",
                "none" if genuine else fam[gen]["attack_type"], OFFICIAL_SPLIT[part], "official", "asvspoof2019"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ASVspoof 2021 LA / DF keys
def parse_2021_line(line: str) -> dict[str, str]:
    """Tolerant parser for 2021 keys, e.g. `LA_0009 LA_E_9332881 alaw ita_tx A07 spoof notrim eval`.

    Locates the key token (bonafide/spoof); the token before it is the attack id ('bonafide' or '-').
    """
    parts = line.split()
    idx = next((i for i, t in enumerate(parts) if t in {"bonafide", "spoof"}), None)
    if idx is None or idx < 2:
        raise ValueError(f"unexpected 2021 key line: {line!r}")
    out = {"speaker": parts[0], "utt": parts[1], "key": parts[idx], "attack": parts[idx - 1],
           "codec": parts[2] if idx > 3 else "-", "subset": parts[idx + 2] if len(parts) > idx + 2 else "-"}
    if len(parts) > idx + 3:
        out["vocoder"] = parts[idx + 3]
    return out


def asvspoof2021(root: str | Path, keys_file: str | Path, track: str) -> pd.DataFrame:
    fam = load_families("asvspoof2019_la")
    rows = []
    for line in Path(keys_file).read_text().splitlines():
        if not line.strip():
            continue
        r = parse_2021_line(line)
        genuine = r["key"] == "bonafide"
        gen = "bonafide" if genuine else r["attack"]
        family = "bonafide" if genuine else fam.get(gen, {}).get("family", f"df_{r.get('vocoder', 'unknown')}")
        attack = "none" if genuine else fam.get(gen, {}).get("attack_type", "unknown")
        rows.append(_row(
            r["utt"], f"ASVspoof2021_{track}_eval/flac/{r['utt']}.flac", 0 if genuine else 1, f"asvspoof2021_{track.lower()}",
            r["speaker"], gen, family, "en", attack, "test", "official", "asvspoof2021",
            codec=r["codec"], subset=r["subset"]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- In-the-Wild
def in_the_wild(root: str | Path) -> pd.DataFrame:
    """meta.csv with columns file, speaker, label ('bona-fide' | 'spoof'). External evaluation only."""
    root = Path(root)
    rows = []
    with open(root / "meta.csv", newline="") as fh:
        for rec in csv.DictReader(fh):
            lab = rec["label"].strip().lower()
            if lab not in {"bona-fide", "bonafide", "spoof"}:
                raise ValueError(f"unexpected In-the-Wild label {rec['label']!r}")
            genuine = lab != "spoof"
            aid = "itw_" + Path(rec["file"]).stem
            rows.append(_row(aid, rec["file"], 0 if genuine else 1, "in_the_wild", rec["speaker"].strip(),
                             "bonafide" if genuine else "unknown", "bonafide" if genuine else "unknown", "en",
                             "none" if genuine else "unknown", "external", "external", "in_the_wild"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- MLAAD (fake only)
MLAAD_COLUMNS = ["path", "original_file", "language", "is_original_language", "duration", "training_data",
                 "model_name", "architecture", "transcript"]  # + optional reference_speaker (v8+)


def mlaad(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    rows = []
    for meta in sorted(root.rglob("meta.csv")):
        with open(meta, newline="") as fh:
            reader = csv.DictReader(fh, delimiter="|")
            missing = [c for c in MLAAD_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{meta}: missing MLAAD columns {missing}")
            for rec in reader:
                rel = rec["path"].lstrip("./")
                rows.append(_row(
                    "mlaad_" + rel.replace("/", "_").rsplit(".", 1)[0], rel, 1, "mlaad",
                    (rec.get("reference_speaker") or "unknown").strip() or "unknown", rec["model_name"],
                    rec["architecture"], rec["language"], "tts", "external", "external", "mlaad"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- WaveFake (+ LJSpeech genuine)
def wavefake(root: str | Path, ljspeech_wavs: str | Path | None = None) -> pd.DataFrame:
    """One sub-directory per generator, e.g. ljspeech_melgan/. Single-speaker -> external only."""
    root = Path(root)
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        corpus, _, arch = d.name.partition("_")
        lang = "ja" if corpus == "jsut" else "en"
        for f in sorted(d.glob("*.wav")):
            rows.append(_row(f"wf_{d.name}_{f.stem}", str(f.relative_to(root)), 1, "wavefake", corpus,
                             d.name, arch or d.name, lang, "tts", "external", "external", "wavefake"))
    if ljspeech_wavs:
        for f in sorted(Path(ljspeech_wavs).glob("*.wav")):
            rows.append(_row(f"lj_{f.stem}", str(f), 0, "ljspeech", "ljspeech", "bonafide", "bonafide", "en",
                             "none", "external", "external", "wavefake"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- toy corpus
def toy(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    fam = load_families("toy")
    rows = []
    with open(root / "meta.csv", newline="") as fh:
        for rec in csv.DictReader(fh):
            genuine = rec["label"] == "0"
            gen = rec["generator"]
            rows.append(_row(rec["audio_id"], rec["file"], int(rec["label"]), "toy", rec["speaker"], gen,
                             "bonafide" if genuine else fam[gen]["family"], "xx",
                             "none" if genuine else fam[gen]["attack_type"], "unassigned", "none", "toy_synthetic"))
    return pd.DataFrame(rows)


BUILDERS: dict[str, Callable[..., pd.DataFrame]] = {"asvspoof2019_la": asvspoof2019_la, "asvspoof2021": asvspoof2021, "in_the_wild": in_the_wild,
            "mlaad": mlaad, "wavefake": wavefake, "toy": toy}


def concat(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat(list(frames), ignore_index=True)
    dup = df["audio_id"].duplicated()
    if dup.any():
        raise ValueError(f"audio_id collision across datasets: {df.loc[dup, 'audio_id'].head().tolist()}")
    return df
