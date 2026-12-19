# Data

Only manifests (`manifests/*.parquet`) and split files (`splits/<scheme>/<fold>.{parquet,json}`) live in git.
Audio goes under `data/raw/` (git-ignored) and is never redistributed. Licences: `license_log.yaml`.

## Getting each dataset (check the licence on the day you download)

| Dataset | Where | Put it at | Build the manifest |
|---|---|---|---|
| ASVspoof 2019 LA (ODC-By) | Edinburgh DataShare, handle 10283/3336 (`LA.zip`) | `data/raw/LA/` | `vf -c configs/data/asvspoof2019_la.yaml build-manifest asvspoof2019_la --root data/raw/LA --out data/manifests/asvspoof2019_la.parquet --workers 8` |
| ASVspoof 2021 LA / DF eval (ODC-By) | Zenodo 4837263 (LA), 4835108 (DF); keys from asvspoof.org | `data/raw/ASVspoof2021/` | `vf build-manifest asvspoof2021 --root data/raw/ASVspoof2021 --builder-args '{"keys_file": "data/raw/ASVspoof2021/keys/DF/CM/trial_metadata.txt", "track": "DF"}' --out data/manifests/asvspoof2021_df.parquet` |
| In-the-Wild (licence conflict, see log) | project page / HF `mueller91/In-The-Wild` | `data/raw/in_the_wild/` | `vf build-manifest in_the_wild --root data/raw/in_the_wild --out data/manifests/itw.parquet` then `vf make-splits ... --scheme external` |
| MLAAD (CC-BY-NC-4.0, gated) | HF `mueller91/MLAAD` | `data/raw/mlaad/` | `vf build-manifest mlaad --root data/raw/mlaad --out data/manifests/mlaad.parquet` |
| WaveFake (licence unverified) | Zenodo via github.com/RUB-SysSec/WaveFake | `data/raw/wavefake/` | `vf build-manifest wavefake --root data/raw/wavefake --builder-args '{"ljspeech_wavs": "data/raw/LJSpeech-1.1/wavs"}' --out ...` |

The key-file path for 2021 differs between releases: point `keys_file` at the file whose lines contain
`bonafide` / `spoof`; the parser locates columns by those tokens and fails loudly on anything else.

Start with a 2,000-5,000 clip prototype subset, then scale to 10,000-30,000 for baselines (Part C, task 4).

## Pipeline

```
vf build-manifest ...      # decode every file: duration, sample rate, PCM SHA-256; corrupt files listed
vf validate-manifest ...   # fails on missing fields / unknown licence / label-attack inconsistency
vf dedup ...               # exact + near-duplicate clusters
vf make-splits ... --clusters ...   # official / speaker / unseen_gen / external, hashes recorded
vf check-leakage --clusters ...     # must PASS before any training
vf audit ...               # class-symmetry report + shortcut probe -> reports/audit/
```
