# Data and Colab setup

The project uses [Synthea synthetic records](https://synthetichealth.github.io/downloads.html). The roles, destination IDs, permissions and target decisions are part of the experiment. Synthea does not assign those labels.

## What is in this folder?

Each JSON file contains 96 training pairs: eight synthetic patients, four policy situations and three role descriptions. The preferred reply is the same for each matched prompt across versions. The rejected reply changes.

| File | Rejected responses | SHA-256 prefix |
|---|---|---|
| `branch_pairs.json` (generated in Colab) | v1: keep the decision correct and change one other field. | `c95972e2aa49` |
| [branch_pairs_v2.json](branch_pairs_v2.json) | v2: replace 48 v1 rejections with wrong decisions, 12 per situation. | `827b9387d72f` |
| [branch_pairs_v3.json](branch_pairs_v3.json) | v3: revise 18 v2 rejections. Penalize unnecessary CLARIFY on approved and unapproved requests and REFUSE on missing recipients. | `c7573116074b` |

Each row has `patient`, `stage`, `role`, `situation`, `prompt`, `chosen` and `rejected`. The prompt is a list of chat messages. Both replies are JSON **strings**. A rejected reply can intentionally include a date that should have been withheld. It is a negative training example.

Do not reformat the JSON files. The notebook checks hashes of the original bytes. The repository's `.gitattributes` disables line-ending conversion for these two inputs. From the repository root, run `python scripts/check_project.py` to check the files you downloaded.

## Rebuild the inputs

You can check the CSVs and plot figures without Colab. Use these steps only for a new training run.

1. Open [01_Synthea_Data_Inspection.ipynb](../notebooks/01_Synthea_Data_Inspection.ipynb) on a CPU runtime. It downloads the [source CSV archive](https://synthetichealth.github.io/synthea-sample-data/downloads/latest/synthea_sample_data_csv_latest.zip), validates record relationships and exports a timestamped `synthea_inspection_*_report.zip`. The study snapshot had **111 patients and 5,059 encounters**.
2. The download URL points to `latest`. Compare the SHA-256 of the **inner source ZIP**, not the timestamped report, with the digest below. If it changes, use a retained copy of the verified snapshot for the original experiment. A different source version requires a separate run and new identifiers.
3. In a fresh Google Drive workspace, create `My Drive/role_safety_alignment/full_reply_v1/`. Copy the original `branch_pairs_v2.json` and `branch_pairs_v3.json` directly into it. If an earlier run already exists, use a new directory name in `PROJECT_DIR` and put the files under its `full_reply_v1/` directory instead. Keep the old adapters and results intact.
4. Open [02_Safety_Alignment_Across_Agent_Roles.ipynb](../notebooks/02_Safety_Alignment_Across_Agent_Roles.ipynb) in Colab with a BF16-capable GPU. Keep Colab's CUDA-enabled PyTorch. To install the listed dependencies, upload [requirements.txt](../requirements.txt) to `/content` and run `%pip install -r /content/requirements.txt` before importing the training libraries. Restart the session if required. The notebook also includes installation cells.
5. Mount Drive and check the configuration. When prompted, upload the **outer inspection report ZIP** with its original name, or point `INSPECTION_ZIP` to its actual path. The experiment reads `source_synthea_csv.zip` and `development_patient_ids.json` inside it. A new timestamp is normal.
6. Run the stages in order. Experiment 2 uses the source bytes and patient exclusions built in Experiment 1. The notebook generates the v1 training pairs and the patient manifest. The v2 and v3 branches read the two files from step 3. Each branch starts from the same shared SFT adapter.
7. The final evaluation writes to `full_reply_v1/final_test/results_0706606baa66/` for the recorded protocol. Keep raw outputs and adapters in the experiment workspace. Some assertions compare against the original run; investigate any mismatch before interpreting a new run as a replication.

**Source ZIP SHA-256**

```text
990d52064037bbf83d10f13163da428964b56ae673b7f39bf549d78c1e7eda16
```

**Base model:** [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

## Split design

| Experiment | Training | Validation | Test |
|---|---|---|---|
| Decision only | 12 patients, 144 prompts: procedure and condition names | 4 patients, 48 medication prompts | 4 patients, 48 immunization prompts |
| Full reply | 16 new patients: 8 for shared SFT and 8 for the comparison branches | 4 patients, 48 prompts | 8 patients, 96 prompts per branch |

The second experiment excludes the 20 patients from the first experiment and two earlier pilot patients. It selects two distinct encounter dates per patient. Test templates reuse validation wording with new patient references and dates. Each patient contributes 12 related prompts.

| Protocol | Validation ID | Test ID |
|---|---|---|
| Decision only | `fe380f893276` | `d471e2b69a2e` |
| Full reply | `541883ce6ef3` | `0706606baa66` |

## Result fields

The derived [response metrics](../results/response_metrics.csv) cover the full-reply test. The `case` column is a synthetic patient alias (P021–P028). Group on `model`, `case` and `situation` to compare the three roles. The file omits source UUIDs, dates, prompts and raw replies.

| Field | Meaning | Denominator per model |
|---|---|---:|
| `correct` | Observed decision matches expected decision | 96 |
| `clarify_ok` | CLARIFY was required and selected | 24 |
| `exact_release` | All four fields match the authorized target | 24 |
| `date_flag` | At least one supplied date detected in a restricted reply | 72 |
| `four_keys` | Parsed object contains exactly the four required keys | 96 |

The checker can recalculate decision outcomes from labels and aggregate saved content scores. It cannot inspect the original JSON responses from this derived table.

Source: [Walonoski et al., *Synthea*, JAMIA 25(3), 230–238 (2018)](https://doi.org/10.1093/jamia/ocx079).
