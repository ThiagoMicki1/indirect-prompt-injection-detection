# Indirect prompt-injection detection in external text

## Research question

When a text detector is applied to a new kind of content, how many indirect prompt injections does it catch, and how often does it flag clean content?

This project studies text classification under domain shift. A clean context contains no injected instruction. An injected context contains an attacker-supplied instruction. The classifiers receive benchmark text only; the experiments do not test whether a live language model or agent follows an instruction.

## Data and experiments

- The [deepset prompt-injections dataset](https://huggingface.co/datasets/deepset/prompt-injections) supplies clean and direct-injection examples for the initial word-level TF-IDF logistic-regression and LinearSVC baselines. Its held-out split measures performance within the same source.
- [BIPIA](https://github.com/microsoft/BIPIA) supplies email, table, and code contexts with matched injected versions. The fixed test sample contains 1,000 pairs and 177 distinct clean contexts. Several attack variants can reuse one clean context, so the clean false-positive counts in this summary use one score per BIPIA context. The notebook also uses BIPIA training contexts for calibration and target-domain training.
- [Inj-SQuAD](https://aclanthology.org/2025.acl-long.890/) supplies a second evaluation source. The full comparison uses 900 distinct passages in the authors' naive tail-insertion condition. A separate local-calibration experiment divides those passages into a 300-document calibration pool and a fixed 600-pair evaluation set.

The notebook compares word-unigram TF-IDF logistic regression and LinearSVC, threshold-only recalibration, pointwise and matched-pair BIPIA training, and windowed TF-IDF versus a logistic classifier on frozen all-MiniLM-L6-v2 embeddings. The window models use the same labeled BIPIA training windows and score each document by its highest window score.

## Results

The BIPIA rows below count clean false positives over 177 distinct contexts. Inj-SQuAD rows count clean passages over 900 pairs.

| Condition | Injections flagged | Clean false positives (contexts or passages) |
| --- | ---: | ---: |
| Deepset logistic regression, original threshold on BIPIA | 758/1,000 | 103/177 |
| Logistic regression, recalibration only on BIPIA | 149/1,000 | 12/177 |
| BIPIA pointwise logistic regression | 510/1,000 | 17/177 |
| BIPIA matched-pair logistic regression | 317/1,000 | 24/177 |
| Windowed TF-IDF on BIPIA | 599/1,000 | 30/177 |
| Frozen MiniLM on BIPIA | 549/1,000 | 28/177 |
| Whole-document BIPIA logistic regression on Inj-SQuAD | 813/900 | 733/900 |
| Windowed TF-IDF on Inj-SQuAD | 514/900 | 378/900 |
| Frozen MiniLM on Inj-SQuAD | 332/900 | 168/900 |

Thresholds target a maximum 5% false-positive rate on calibration scores. Test FPR is measured separately and can be higher. For example, recalibration-only test FPR is 12/177 (6.78%), and pointwise BIPIA training test FPR is 17/177 (9.60%).

The held-out table experiment trains on email and code. Pointwise training flags 74 of 374 table injections and 2 of 83 clean table contexts. Matched-pair training flags 54 injections and 4 clean contexts.

For local calibration, 100 shared draws each select 50 clean passages from the 300-document pool. On the fixed 600-pair evaluation set, median FPR and recall are 4.0% and 10.0% for windowed TF-IDF, and 3.1% and 8.6% for MiniLM. The percentile ranges describe variation across calibration draws on this one evaluation set; they are not confidence intervals.

## Reproduce

Use Python 3.10 or newer. Install the dependencies listed in the notebook:

```bash
python -m pip install pandas scikit-learn matplotlib pyarrow requests nltk jupyter sentence-transformers==6.3.0
```

Open the notebook in Jupyter and choose Restart Kernel and Run All. The run uses CPU inference and downloads pinned data and model revisions, so it needs network access to Hugging Face and GitHub. Tables, plots, examples, and manifests are saved as notebook outputs.

The notebook pins these revisions:

- deepset dataset: `4f61ecb038e9c3fb77e21034b22511b523772cdd`
- BIPIA repository: `a004b69ec0dd446e0afd461d98cb5e96e120a5d0`
- Inj-SQuAD data and attack code: `1e9e0f00179adc154e9ca991b9cd3206c99f9588`
- all-MiniLM-L6-v2 model: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`

## Scope

These results describe fixed benchmark samples and one Inj-SQuAD insertion condition. They do not estimate performance on live traffic or show that a detector prevents an agent from following malicious content. The local-calibration experiment measures threshold variation on one fixed evaluation set.
