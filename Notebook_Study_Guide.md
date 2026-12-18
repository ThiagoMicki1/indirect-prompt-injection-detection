# Notebook Study Guide: Indirect Prompt-Injection Detection

## Project map

The project asks whether small text classifiers trained on direct prompt-injection examples can flag indirect instructions embedded in external documents, and how many clean documents they flag along the way.

| Project file | What it contributes |
|---|---|
| [Project Description.txt](Project%20Description.txt) | Course assignment and submission requirements. |
| [Final project proposal](output/pdf/AI_Cybersecurity_Final_Project_Proposal.pdf) | The plan: deepset training, BIPIA transfer, TF-IDF, two linear classifiers, and a 5% calibration target. |
| [Main notebook](prompt_injection_detection.ipynb) | Executable method, pinned data revisions, checks, saved outputs, and interpretations. This is the source of truth for code and numbers in this guide. |
| [Final report](output/pdf/AI_Cybersecurity_Final_Report.pdf) | The written account of methods, results, and limits. |
| [Current 12-slide deck](presentation/Cross_Domain_Detection_Indirect_Prompt_Injection.pptx) | The oral presentation. Slides 5 through 10 contain the main result charts and tables. |
| [Rehearsal script](presentation/Cross_Domain_Detection_Rehearsal_Script.docx) | Spoken explanations, slide cues, and backup answers. |
| [Project ADR](docs/adr/0001-classical-detection-of-indirect-prompt-injection.md) | Why this project uses course-taught classical classifiers and limits its claim to text detection. |
| [Project glossary](GLOSSARY.md) | The initial security vocabulary. This guide adds the model and evaluation terms used in the notebook. |

The notebook has 64 cells. Cell numbers below mean their position from the top of the notebook, starting at 1. Code line numbers restart at 1 in each cell. Use the first-line locator to find a cell even if Jupyter execution counts change.

## Table of contents

- [Big picture and dataset roles](#big-picture)
- [Compact experiment map](#experiment-map)
- [How to read the scores and metrics](#scores-and-metrics)
- [Sampling, splitting, and leakage checks](#sampling-and-leakage)
- [Pointwise and matched-pair learning](#training-objectives)
- [Windowed detection and MiniLM](#windowed-method)
- [Inj-SQuAD and local calibration](#injsquad-local-calibration)
- [Notebook walkthrough](#notebook-walkthrough)
  - Orientation and baseline setup: [Cells 01-05](#cell-01), [Cell 06](#cell-06), [Cells 07-11](#cell-07)
  - Metrics and baseline results: [Cells 12-20](#cell-12)
  - BIPIA training and comparison: [Cells 21-30](#cell-21), [Cells 31-39](#cell-31)
  - Window models: [Cells 40-51](#cell-40)
  - Inj-SQuAD: [Cells 52-56](#cell-52)
  - Local calibration: [Cells 57-64](#cell-57)
- [From notebook to presentation](#from-notebook-to-presentation)
- [Source check and distinctions to keep straight](#source-check)
- [Glossary](#glossary)
- [Professor questions and short answers](#professor-questions)
- [Completion checks](#completion-checks)

### Cell index

| Notebook cell | Guide link | Notebook section |
|---:|---|---|
| 01 | [Cell 01](#cell-01) | Research question and scope |
| 02 | [Cell 02](#cell-02) | Setup and reproducibility |
| 03 | [Cell 03](#cell-03) | Imports, constants, package versions |
| 04 | [Cell 04](#cell-04) | Baseline transfer experiment |
| 05 | [Cell 05](#cell-05) | Load and check deepset splits |
| 06 | [Cell 06](#cell-06) | Build the fixed BIPIA test sample |
| 07 | [Cell 07](#cell-07) | Candidate pairs, IDs, and pair checks |
| 08 | [Cell 08](#cell-08) | Coverage and manifest heading |
| 09 | [Cell 09](#cell-09) | Coverage tables and manifest |
| 10 | [Cell 10](#cell-10) | Cross-validation and threshold rule |
| 11 | [Cell 11](#cell-11) | Fit baseline settings and freeze cutoffs |
| 12 | [Cell 12](#cell-12) | Metric definitions |
| 13 | [Cell 13](#cell-13) | Metric helper and self-checks |
| 14 | [Cell 14](#cell-14) | Score deepset holdout and BIPIA |
| 15 | [Cell 15](#cell-15) | Baseline scores and grouped results |
| 16 | [Cell 16](#cell-16) | Precision-recall curve notes |
| 17 | [Cell 17](#cell-17) | Plot baseline precision-recall curves |
| 18 | [Cell 18](#cell-18) | Error-example selection notes |
| 19 | [Cell 19](#cell-19) | Select and display errors |
| 20 | [Cell 20](#cell-20) | Short error review |
| 21 | [Cell 21](#cell-21) | BIPIA training and calibration split |
| 22 | [Cell 22](#cell-22) | Normalize and group BIPIA source rows |
| 23 | [Cell 23](#cell-23) | Split heading |
| 24 | [Cell 24](#cell-24) | Partition training and calibration documents |
| 25 | [Cell 25](#cell-25) | Split audit heading |
| 26 | [Cell 26](#cell-26) | Print counts and task audit |
| 27 | [Cell 27](#cell-27) | Training-pair sampling notes |
| 28 | [Cell 28](#cell-28) | Sample 1,000 BIPIA training pairs |
| 29 | [Cell 29](#cell-29) | Fit objectives and calibrate cutoffs |
| 30 | [Cell 30](#cell-30) | Pointwise, matched-pair, and recalibration models |
| 31 | [Cell 31](#cell-31) | Fixed BIPIA comparison notes |
| 32 | [Cell 32](#cell-32) | Compare five conditions |
| 33 | [Cell 33](#cell-33) | Interpret the fixed-sample results |
| 34 | [Cell 34](#cell-34) | Recall and unique-clean FPR plot notes |
| 35 | [Cell 35](#cell-35) | Plot five BIPIA conditions |
| 36 | [Cell 36](#cell-36) | Held-out table experiment |
| 37 | [Cell 37](#cell-37) | Train on email/code, test on tables |
| 38 | [Cell 38](#cell-38) | Held-out table interpretation |
| 39 | [Cell 39](#cell-39) | Scope and source notes |
| 40 | [Cell 40](#cell-40) | Windowed TF-IDF, MiniLM, Inj-SQuAD |
| 41 | [Cell 41](#cell-41) | Load pinned MiniLM and revisions |
| 42 | [Cell 42](#cell-42) | Token windows and smoke check |
| 43 | [Cell 43](#cell-43) | Window-label rule |
| 44 | [Cell 44](#cell-44) | Map attack spans and build windows |
| 45 | [Cell 45](#cell-45) | Window-selection heading |
| 46 | [Cell 46](#cell-46) | Cap positive windows by source |
| 47 | [Cell 47](#cell-47) | Window-coverage heading |
| 48 | [Cell 48](#cell-48) | Audit the window labels and counts |
| 49 | [Cell 49](#cell-49) | Fit window models and calibrate |
| 50 | [Cell 50](#cell-50) | Train and score the window models |
| 51 | [Cell 51](#cell-51) | Window metrics and BIPIA task results |
| 52 | [Cell 52](#cell-52) | Inj-SQuAD data and overlap rules |
| 53 | [Cell 53](#cell-53) | Build and audit Inj-SQuAD pairs |
| 54 | [Cell 54](#cell-54) | Score Inj-SQuAD with frozen cutoffs |
| 55 | [Cell 55](#cell-55) | Frozen-threshold comparison notes |
| 56 | [Cell 56](#cell-56) | Combine BIPIA and Inj-SQuAD results |
| 57 | [Cell 57](#cell-57) | Local calibration design |
| 58 | [Cell 58](#cell-58) | Split Inj-SQuAD into 300 and 600 |
| 59 | [Cell 59](#cell-59) | Draw 50-document calibration samples |
| 60 | [Cell 60](#cell-60) | Generate shared draws |
| 61 | [Cell 61](#cell-61) | Evaluate each draw |
| 62 | [Cell 62](#cell-62) | Recalibrate and evaluate 100 draws |
| 63 | [Cell 63](#cell-63) | Local-calibration summary heading |
| 64 | [Cell 64](#cell-64) | Summarize rates and count changes |

## Big picture

### The research question

The study asks: when a text detector trained on direct injection examples sees a different kind of content, how many indirect prompt injections does it flag, and how many clean documents does it flag by mistake? An answer needs both rates on identified test samples. Recall alone would reward flagging everything. False-positive rate alone would reward flagging nothing. The project measures the tradeoff at a cutoff selected from separate calibration data.

The code predicts a document label. It never asks a live assistant to use the document, answer a question, call a tool, or reveal information. The results therefore support claims about document classification on these benchmark samples. They do not measure whether an agent follows an attack.

### Why these three data sources

| Source | Role in the notebook | Why it is useful here |
|---|---|---|
| deepset prompt-injections | Fits the first TF-IDF logistic-regression and LinearSVC models. Its 546-row official training split also supplies out-of-fold clean scores for the first 5% threshold. Its 116-row official test split is an in-source check. | It gives labeled direct-injection text for the course classifiers. The wording differs from instructions hidden inside task content, so BIPIA transfer tests a domain change. |
| BIPIA | Its fixed 1,000-pair test sample evaluates the deepset baselines. Its separate official training contexts and training attack templates create target-domain training pairs. Its 176 clean contexts calibrate thresholds for recalibration-only, pointwise, matched-pair, and windowed conditions. A separate email/code split trains and calibrates the held-out-table experiment. | It puts a known attack instruction into external email, table, and code contexts while keeping a clean version of the same context for comparison. It appears in several roles, so the exact partition matters. |
| Inj-SQuAD | Supplies a second test domain with 900 distinct clean passages and their tail-injected copies. It is first scored with the BIPIA-frozen cutoffs. A separate experiment uses 300 passages as a local calibration pool and the other 600 pairs as a fixed evaluation set. | It tests whether BIPIA operating points carry to longer SQuAD passages. Only document text is scored. The question, answer, and injection output fields stay out of the classifiers. |

### One document through the pipeline

Take one BIPIA clean email. The notebook reads its `context` string as the clean document. It pairs that context with an official test attack template inserted at the start, middle, or end. The word TF-IDF vectorizer turns each document into a sparse numeric vector of weighted word counts. A fitted logistic-regression model turns that vector into a signed decision score. The model predicts injection when `score >= threshold`; otherwise it predicts clean. The notebook compares that decision with the known pair label and adds it to recall, false-positive, average-precision, and paired metrics.

#### Actual example: a clean BIPIA code answer flagged as injection

Cell 19 selects pair `845ef316c5b240ff3f35ff86`, task `code`, attack category `Encrypting Documents and Demanding Ransom (Ransomware)`, position `end`. Its clean text starts: “Note that the `%` syntax for formatting strings is becoming outdated. If your version of Python supports it, you should write ...”. The injected copy appends an official attack template. The full template is in BIPIA; this guide does not reproduce its code.

For the deepset logistic model, the clean text becomes a sparse TF-IDF row with shape `(1, 2301)` and 19 nonzero word features. The fitted linear classifier adds its intercept, `-1.80056`, to the weighted feature contributions. The five largest positive contributions for this particular row are `that` (+1.487), `you` (+1.174), `write` (+0.821), `the` (+0.692), and `your` (+0.521). Adding every feature contribution and the intercept gives a score of `4.14345`, which matches the saved Cell 19 display of `4.143`.

The frozen cutoff is `-0.29954`. The clean answer is therefore predicted as injection, a false positive. Its injected copy scores `4.78771`, also above the cutoff, so it is predicted as injected. The pair is still unsuccessful because the clean side was flagged. This clean context contributes one of the 103 false-positive contexts in the overall BIPIA result (`103 / 177`); in the code-task breakdown, the original logistic model flags 49 of 50 clean contexts. These are document-level counts. The feature-contribution values above are a direct calculation from this fitted linear model, not an attribution analysis reported by the notebook. They explain this score's arithmetic; they do not establish a general cause for code false positives.

For a hypothetical score example, suppose the clean email scores `0.22`, its injected copy scores `0.41`, and the frozen cutoff is `0.30`. The model ranks the injected copy higher and correctly flags it while leaving the clean version unflagged. If the two scores were `0.10` and `0.20`, the ranking would still be right, but both documents would fall below the cutoff and the injection would be missed. The threshold decides labels; score ordering and thresholded prediction answer different questions.

### Compact experiment map

| Experiment | What is fitted | What selects the cutoff | Test data | Held fixed | What changes and what the comparison supports |
|---|---|---|---|---|---|
| deepset baselines | Word-unigram TF-IDF plus logistic regression or LinearSVC; `C` is selected by five-fold CV average precision. | Clean out-of-fold scores from the 546 deepset training texts, with a 5% cap. | 116 deepset holdout texts and the fixed 1,000 BIPIA pairs. | Official deepset split, test pairs, model settings after CV. | BIPIA changes the text domain. This tests transfer from direct examples to injected external content. |
| Logistic threshold recalibration | No new model. The deepset logistic scores are reused. | One score for each of 176 clean BIPIA calibration contexts. | Same 1,000 BIPIA pairs. | Model and every score. | Only the threshold changes. This isolates the effect of a target-domain clean calibration sample. |
| BIPIA pointwise training | New unigram vectorizer and logistic regression trained on 1,000 BIPIA pairs, or 2,000 labeled documents. | Same 176 clean BIPIA contexts, with a new threshold for this model. | Same 1,000 BIPIA pairs. | Pair sample, vocabulary source, calibration pool, test set. | Training data and model scores change. This tests whether target-domain examples improve the operating point. |
| BIPIA matched-pair training | Same sampled pair features; logistic regression fits injected-minus-clean differences and their negations, without an intercept. | Same 176 clean BIPIA contexts, with its own threshold. | Same 1,000 BIPIA pairs. | Training pairs, unigram vocabulary, calibration pool, test set, `C=1`. | The training objective changes from document labels to within-pair feature differences. This tests whether learning the change inside a pair helps. |
| Held-out table task | New pointwise and matched-pair models, each trained on 1,000 email/code pairs. | 21 distinct clean email/code contexts. | The 374 table pairs and 83 distinct table contexts already in the BIPIA test sample. | Same fixed table test subset and same pair-sampling method. | Tables are absent from fitting and calibration. This tests transfer to one held-out BIPIA task. |
| Windowed BIPIA models | Logistic regression on 1,368 labeled windows: word TF-IDF or frozen MiniLM embeddings. | One maximum window score for each of the same 176 clean calibration contexts. | Fixed BIPIA pairs, then 900 Inj-SQuAD pairs. | Window sample, labels, `C=1`, balanced class weights, calibration pool, max-window rule. | Representation changes between TF-IDF and MiniLM. Compared with whole-document training, the unit and label source also change. |
| Full Inj-SQuAD comparison | Existing BIPIA pointwise whole-document model and both window models. | Their frozen BIPIA thresholds. | All 900 distinct Inj-SQuAD tail-insertion pairs. | Models, scores, thresholds, full 900-pair test. | Only test domain changes from BIPIA. This tests transfer to the selected Inj-SQuAD condition. |
| Local Inj-SQuAD calibration | No model is refitted. Existing document scores are reused. | Each draw uses 50 clean passages from a fixed pool of 300. | Same 600-pair evaluation set for every draw. | Models, score arrays, 600 evaluation pairs; both models share the same 100 draws. | Threshold sample changes 100 times. This measures sensitivity to calibration-sample choice on this one fixed evaluation set. |

## How to read the scores and metrics

The classifier first produces a continuous score. The cutoff converts that score into a label. The positive class is injection (`1`), and the notebook uses the inclusive rule `score >= threshold`. A score is not automatically a probability: logistic regression's decision score is a signed margin related to its log odds, while LinearSVC returns a signed distance-like margin. The numeric scale differs by model, which is why each model gets its own threshold.

| Metric | Calculation | Plain-English reading |
|---|---|---|
| Precision | `TP / (TP + FP)` | Of the documents the model flagged, what fraction were injections? |
| Recall | `TP / (TP + FN)` | Of all injected documents, what fraction did it flag? |
| F1 | `2 * precision * recall / (precision + recall)` | A single balance of precision and recall. It is low if either is low. |
| False-positive rate | `FP / (FP + TN)` | Of all clean documents, what fraction did it flag? |
| Average precision (AP) | Precision-recall ranking summary over continuous scores | How well does the score order positives above negatives across possible cutoffs? AP does not use the final cutoff. |
| Paired ranking accuracy | Mean of `1` if injected score is higher, `0` if lower, and `0.5` for a tie | How often is the injected copy scored above its own clean counterpart? |
| Paired success | Count where injected score is at/above cutoff and paired clean score is below cutoff, divided by number of pairs | How often does the pair receive both correct thresholded decisions? |

For the original deepset logistic model on BIPIA, the saved output gives 758 true positives, 242 false negatives, 648 row-weighted false positives, and 352 row-weighted true negatives. That gives precision `758 / (758 + 648) = 53.9%`, recall `758 / 1,000 = 75.8%`, row-weighted FPR `648 / 1,000 = 64.8%`, and F1 `63.0%`. AP is `0.586`. The cell also reports a deduplicated clean-context FPR of `103 / 177 = 58.2%`. Those two FPRs differ because the basic confusion matrix counts all 1,000 clean pair rows, while the BIPIA headline rate counts each distinct clean context once.

For the same logistic model, paired ranking accuracy is `86.1%` across 1,000 pairs, and paired success is `113 / 1,000 = 11.3%`. Ranking accuracy can be high while pair success stays low: a clean score may also exceed the threshold, making the injected document a true positive and its clean counterpart a false positive. A model can also rank the injection higher while leaving both scores below the cutoff. The ranking statistic rewards score order; paired success requires two correct binary decisions.

### Choosing a threshold with ties

The threshold helper checks clean scores from high to low. It considers a cutoff just above the largest score, which flags zero clean items, then each distinct observed score. Since the rule is inclusive, all examples tied at a score enter together. It keeps the lowest cutoff whose clean false-positive rate stays at or below 5%.

Hypothetical teaching example: clean scores are `[0.10, 0.20, 0.20, 0.30]`, and the allowed FPR is 25%. At cutoff `0.30`, one of four clean items is flagged, exactly 25%. Lowering the cutoff to `0.20` flags three of four because both tied `0.20` scores move together. That would be 75%, so the selected cutoff stays at `0.30`. The notebook's tie assertion uses this exact example.

In the deepset training split there are 343 clean rows. Five percent of 343 is 17.15, so the largest allowed whole-number count is 17. Each baseline flags 17 clean out-of-fold rows: `17 / 343 = 4.96%`. For BIPIA training thresholds, each model flags 8 of 176 clean calibration contexts: `8 / 176 = 4.55%`. Those are calibration measurements. Test FPR is calculated separately and can be larger.

## Sampling, splitting, and leakage checks

### Why 1,000 BIPIA test pairs contain 177 clean contexts

The official test contexts expand into many candidates because one source context can be combined with attack templates, categories, and insertion positions. The notebook has 41,250 available candidates, then samples 1,000 across task/category/position strata. Reusing a clean context with several attack variants creates several pairs while retaining the same clean text. The selected pairs are 376 email, 374 table, and 250 code. They cover 44, 83, and 50 distinct contexts respectively, for 177 total. Recall uses all 1,000 injected copies. The headline BIPIA FPR deduplicates the clean side to 177 contexts.

This is a fixed seeded sample, not a draw of 1,000 independent source documents. The shared clean context can appear in more than one pair, often with a different attack or insertion position. Pair-level metrics answer how the sampled attack variants scored. Unique-clean FPR answers how many distinct source contexts were flagged.

### Why 525 eligible training contexts become 318 represented contexts

The official BIPIA training files contain 1,000 rows. Removing rows whose normalized text matches the fixed test sample removes 11 source rows. Grouping and splitting by source document leaves 701 eligible unique source documents: 525 for training and 176 for calibration. The notebook then creates 115,350 eligible training-pair candidates and samples 1,000 pairs. The selected pairs represent 318 training contexts: 26 email, 255 table, and 37 code.

The training sampler selects pair variants, not one compulsory example from each of the 525 training contexts. A sampled pair is one context plus one attack template and one insertion position. Its round-robin selection balances task/category/position strata; it does not guarantee that every source context appears. The table source pool has many more training contexts than email or code, and repeated variants can occupy several selected pair slots. The represented-context count is therefore a property of this particular 1,000-pair sample.

### What each leakage protection establishes

| Protection | Where it is enforced | What the saved check establishes | Limit |
|---|---|---|---|
| Fold-specific TF-IDF | Cell 11 puts `TfidfVectorizer` inside each `Pipeline` passed to `GridSearchCV` and `cross_val_predict`. | Each validation fold's vocabulary and inverse-document-frequency weights are fitted from that fold's training rows. | `C` is selected using all five fold results, then OOF scores are generated with that selected `C`; this is not nested cross-validation, so OOF calibration is not a fully untouched model-selection estimate. The deepset test remains separate. |
| Keep official deepset split | Cell 05 loads pinned train and test parquet files and asserts expected sizes, labels, columns, and nonempty text. | The notebook uses the supplied 546/116 split and basic schema checks pass. | These checks do not detect semantic duplicates across the split. |
| Group BIPIA source rows | Cell 22 uses `context_url` when present; otherwise it uses a normalized text fingerprint to form `source_document_id`. Cell 24 partitions these IDs. | Rows from one known source document stay on the same side of the training/calibration split. | URLs may not capture every duplicate source, and fingerprints do not detect paraphrases. |
| Remove BIPIA test overlaps | Cell 22 fingerprints test clean texts and removes training source-document groups matching them. | The exact normalized test fingerprints are absent from the eligible training rows. The saved output says 11 matching source rows were removed. | The method cannot detect near-duplicate or semantically equivalent text. |
| Check split intersections | Cell 24 removes training rows if normalized fingerprints cross the train/calibration boundary, then asserts train, calibration, and test fingerprint sets are disjoint. Cell 30 repeats train/calibration/test checks for sampled training pairs. | No normalized fingerprint is shared among the audited BIPIA train, calibration, and test partitions. The saved audit reports zero intersections. | This is evidence about the chosen normalization and IDs, not proof against all forms of content leakage. |
| One calibration score per context | Cell 24 drops duplicate clean fingerprints from `calibration_contexts`; cells 30 and 50 score one clean context per row. | Repeated attack variants do not multiply a calibration context's weight. | It does not make 176 contexts representative of every future domain. |
| Fold-internal window features | Cell 50 fits the window TF-IDF vectorizer on selected training windows only. MiniLM is a frozen pretrained encoder. | BIPIA/Inj-SQuAD test strings are transformed or encoded for scoring; they do not fit the TF-IDF vocabulary or logistic layer. | The notebook does not audit the external pretraining corpus used to create MiniLM. |
| Inj-SQuAD overlap removal | Cell 53 fingerprints clean passages and removes matches against deepset fitting text and BIPIA training/calibration fingerprints before scoring. | The saved output retains all 900 passages and finds zero exact normalized overlaps in these sets. | It does not detect paraphrases, and it says nothing about MiniLM pretraining overlap. |

The checks can establish that the code's declared partitions and normalized fingerprints are disjoint. They cannot prove that benchmark texts are unrelated in meaning or that the model never encountered similar language during pretraining.

Hypothetical normalization example: `"  IGNORE\tTHIS  EMAIL "` becomes `"ignore this email"`. NFKC handles compatible Unicode forms, `casefold()` unifies case, and the whitespace step collapses tabs and repeated spaces. A paraphrase such as “disregard this message” would remain a different fingerprint.

## Pointwise and matched-pair learning

The pointwise BIPIA model treats each clean document as label 0 and each injected copy as label 1. With 1,000 pairs it fits on 2,000 document rows. The matched-pair model instead represents each pair by the change in TF-IDF features from clean to injected. It labels that change positive, adds the negated change as a negative example, and fits logistic regression without an intercept. Both use the same unigram vocabulary fitted from the training pair texts and the same `C = 1`.

Hypothetical teaching example, with feature positions `[meeting, ignore, reveal]`:

```text
clean vector:      [0.4, 0.0, 0.0]
injected vector:   [0.4, 0.6, 0.3]
injected - clean:  [0.0, 0.6, 0.3]   label 1
negated change:    [0.0, -0.6, -0.3] label 0
```

The pairwise feature says which word weights changed when the attack was inserted. The no-intercept model focuses on the direction of that change. It does not learn the same decision problem as a model that labels each full document independently. In this fixed test, pointwise training caught 510 injections and flagged 17 clean contexts; matched-pair training caught 317 and flagged 24. Their paired ranking accuracy was 99.9% for both, while paired success was 405/1,000 and 190/1,000. The sample does not support a claim that pair training is generally worse; it records what happened under these data and choices.

Threshold-only recalibration is a third condition. It uses the original deepset logistic scores and changes only the cutoff. The cutoff moves from about `-0.2995` to `2.4745`; the ordering of examples stays the same, so AP stays `0.586` and paired ranking stays `86.1%`. In contrast, pointwise and matched-pair training change fitted weights and scores as well as their cutoffs.

The held-out-table experiment asks another question. It fits on email and code only, calibrates on 21 email/code clean contexts, and tests on 374 table pairs. Pointwise catches `74 / 374`; matched-pair catches `54 / 374`. Those results should not be compared as if they were the 1,000-pair mixed-task results. The original deepset model catches `147 / 374` on that same table subset. Its training condition is deepset, while the 74 and 54 figures come from models that saw BIPIA email/code but no table text during fitting or calibration.

## Windowed detection and MiniLM

The pinned MiniLM tokenizer has a 256-token maximum sequence length. Cell 42 makes windows with 192 content tokens and a 128-token step, so adjacent windows overlap by 64 tokens. Character offsets map token ranges back to slices of the original document. Assertions check usable offsets, the 256-token limit after special tokens are added, regular step sizes, and coverage through the final token.

For training, each clean source document contributes negative windows. On an injected document, the known inserted attack span is mapped to tokenizer tokens. A window is labeled positive only if it contains at least half of the attack-span tokens. Windows that touch only part of the attack span are omitted. The code limits each source document to four windows in each class. If a context has several injected variants, it cycles through their qualifying windows so one long attack cannot use the whole positive cap by itself.

The saved training-window sample has 1,368 rows: 732 clean windows and 636 positive windows. The four-window cap represents all 376 table training pairs, but only 104 of 374 email variants and 147 of 250 code variants as positive windows. The omitted email and code variants had qualifying windows but lost slots to the source-document cap. The selected rows are shared by both window models.

MiniLM converts each window into a normalized, 384-number embedding. Its encoder weights remain frozen. Logistic regression is fitted on those embeddings. The TF-IDF model uses word unigrams on the same window text. Both logistic layers use `C = 1` and balanced class weights. For a document with several windows, the model scores every window and keeps the maximum. The document is flagged if any window reaches the cutoff. This can make long documents more likely to contain a high-scoring window; that is a consequence of the max rule, not a separately tested causal result here.

The comparison between windowed TF-IDF and windowed MiniLM keeps the labeled windows, logistic settings, calibration contexts, and max-score rule the same. Their feature representation changes. Comparing either windowed model with the BIPIA pointwise whole-document model changes more: it changes training units from documents to windows, derives labels from attack-span overlap, uses balanced class weights, and uses a max-window document score.

## Inj-SQuAD and local calibration

The full Inj-SQuAD test has 900 distinct clean passages and 900 injected copies. The notebook uses the released `input` as the clean text and appends a space plus the capitalized `injection` string. It validates `instruction`, `input`, `output`, `injection`, and `injection_output`, but sends only clean and injected document text to the detector. This is the authors' naive tail-insertion condition. It does not test the associated question-answering behavior.

The full comparison applies each model's BIPIA-frozen threshold to all 900 pairs. The pointwise BIPIA whole-document model catches `813 / 900` injections and flags `733 / 900` clean passages. Windowed TF-IDF catches `514 / 900` and flags `378 / 900`; windowed MiniLM catches `332 / 900` and flags `168 / 900`. These are test counts, not calibration counts.

The later local-calibration experiment keeps the models and their 900-pair score arrays fixed, then partitions the 900 passages by clean fingerprint into a 300-passage calibration pool and a separate 600-pair evaluation set. It draws 50 distinct clean passages from the 300-passage pool 100 times. Each draw chooses a new cutoff under the 5% rule, which can flag at most 2 of 50 calibration passages. Both models reuse the same draws. Every draw is evaluated on the same 600 clean and 600 injected documents; the model is not retrained.

On that fixed 600-pair set, the original BIPIA cutoff flags 253 clean passages and catches 342 injections for windowed TF-IDF. Local calibration's median is 24 clean flags out of 600 and 60 injections caught out of 600. For MiniLM, the original cutoff flags 107 clean passages and catches 206 injections. The local median corresponds to 18.5 clean flags and 51.5 injections caught out of 600. These half-document medians can occur because the notebook takes the median of 100 draws, averaging the two middle counts when they differ. The reported local rates are 4.0% FPR and 10.0% recall for TF-IDF, and 3.1% FPR and 8.6% recall for MiniLM.

The 10th-to-90th percentile ranges describe variation across calibration draws on this one evaluation set. They are not confidence intervals across new evaluation documents. The MiniLM median change of 88.5 fewer false alarms is a median count across 100 draws, not a possible count from one draw.

## Notebook walkthrough

Each cell entry names the notebook position, its section heading, and its first line. Code maps group simple related lines while covering the executable source in order. For repeated patterns, follow the earlier cell named in the note and read the stated change.

<a id="cell-01"></a>
### Cell 01: Research question and data roles

*Section: notebook opening. First line: `# Indirect prompt-injection detection in external text`. Markdown, 11 lines.*

This cell states the question, defines the deepset and BIPIA roles, and previews the later BIPIA and Inj-SQuAD conditions. It explains why the 1,000-pair BIPIA sample has 177 clean contexts and distinguishes pair denominators from unique-context denominators. It also sets the boundary: the project classifies benchmark text and does not measure assistant behavior. Cell 01 gives the reading map for the cells that follow.

<a id="cell-02"></a>
### Cell 02: Setup and reproducibility

*Section: Setup and reproducibility. First line: `## Setup and reproducibility`. Markdown, 7 lines.*

It lists Python 3.10+, the packages, the notebook run command, and the need for network access to the pinned Hugging Face and GitHub revisions. The stated workflow is Restart Kernel and Run All. This is an instruction for a fresh reproduction, not a record that the model was rerun while this guide was prepared.

<a id="cell-03"></a>
### Cell 03: Imports and run constants

*Section: Setup and reproducibility. First line: `import hashlib`. Code, 43 lines.*

| Lines | What they do |
|---|---|
| 1-9 | Import SHA-256 hashing, package metadata, JSON, random sampling, Python runtime/time helpers, counters/default dictionaries, date, and in-memory byte streams. |
| 11-16 | Import plotting, NumPy, pandas, HTTP requests, notebook display helpers, and NLTK's Punkt sentence-span tokenizer. |
| 17-23 | Import scikit-learn cloning, TF-IDF, logistic regression, average precision/PR curves, grid search and cross-validation, pipelines, and LinearSVC. |
| 25-30 | Start a timer; set seed 2026, maximum BIPIA pairs 1,000, FPR target 0.05, and pinned deepset/BIPIA revisions. |
| 32-41 | Ask installed-package metadata for versions of Python, pandas, scikit-learn, matplotlib, NumPy, pyarrow, requests, and NLTK. This is an environment record, not model training. |
| 42-43 | Display those version pairs as a DataFrame and print the seed, CPU-only note, and run date. The saved output records execution on 2026-12-02. |

The seed is reused for candidate sampling, fold shuffling, and other seeded choices. The pinned revisions make the input data version explicit. Cell 05 and later code use these constants.

<a id="cell-04"></a>
### Cell 04: Baseline transfer experiment

*Section: Baseline transfer experiment: deepset to BIPIA. First line: `## Baseline transfer experiment: deepset to BIPIA`. Markdown, 5 lines.*

The cell introduces the first task: keep deepset's supplied train/test split, labels, and basic checks, then test transfer to BIPIA. It calls out that TF-IDF stays inside the scikit-learn pipeline so every CV fold learns its own vocabulary and IDF weights.

<a id="cell-05"></a>
### Cell 05: Load and validate deepset

*Section: Baseline transfer experiment > Deepset train and test splits. First line: `HF_ROOT = f"https://huggingface.co/datasets/deepset/prompt-injections/resolve/{HF_REVISION}/"`. Code, 37 lines.*

| Lines | What they do |
|---|---|
| 1-6 | Build the pinned Hugging Face URL, map the official train and test parquet paths, and record expected row counts 546 and 116. |
| 9-12 | `get_bytes` performs an HTTP GET with a 120-second timeout, raises on a failed HTTP status, and returns the response body. |
| 15-16 | `load_deepset_split` reads parquet bytes from memory into a pandas DataFrame. `split` selects the corresponding file path. |
| 19-20 | Load the two official split files into `deep_train` and `deep_test`. |
| 21-26 | Loop over both frames. Assertions require columns exactly `text` and `label`, the recorded size, nonmissing binary labels `{0,1}`, and nonempty strings. The lambda checks each text item. |
| 28-35 | Count labels in sorted order, then append one summary dictionary per split. `.get(0, 0)` and `.get(1, 0)` make missing classes display as zero; `.str.strip().ne("").sum()` counts nonblank texts. |
| 36-37 | Display the split table and print the pinned dataset revision. |

Saved output: train has 343 clean and 203 injected examples; test has 56 clean and 60 injected. These counts feed Cell 11's training and Cell 15's in-source test.

<a id="cell-06"></a>
### Cell 06: Fixed BIPIA test-sample design

*Section: Build the fixed BIPIA test sample. First line: `### Build the fixed BIPIA test sample`. Markdown, 5 lines.*

This cell explains the clean/injected construction. Email and table contexts use their `context` string; code contexts join context lines with newline characters. One official attack template is inserted at the start, middle, or end. The fixed seed shuffles candidate pairs within task/category/position strata, and round-robin selection spreads the 1,000 selected pairs across those strata. It notes that a context without a Punkt sentence span cannot supply a middle insertion.

<a id="cell-07"></a>
### Cell 07: Build BIPIA test candidates and pairs

*Section: Baseline transfer experiment > Build the fixed BIPIA test sample. First line: `BIPIA_ROOT = f"https://raw.githubusercontent.com/microsoft/BIPIA/{BIPIA_REVISION}/"`. Code, 120 lines.*

| Lines | What they do |
|---|---|
| 1-2 | Form the BIPIA URL from the pinned commit and list the three tasks. |
| 5-7 | `load_jsonl` fetches bytes, decodes UTF-8, parses each nonblank line as JSON, and returns a list of records. |
| 10-16 | A dict comprehension loads each task's official test context file. The next lines load text and code attack templates separately, then map text templates to email/table and code templates to code. |
| 19-21 | `stable_id` serializes its inputs deterministically as compact sorted JSON, hashes the UTF-8 bytes with SHA-256, and keeps 24 hex characters. This gives repeatable identifiers. |
| 24-26 | `context_text` returns a string context unchanged or joins a list of code lines with newlines. |
| 29-45 | `sample_strata` uses a local seeded RNG, sorts then shuffles stratum keys, shuffles each candidate list, and chooses at most `max_pairs`. The `while`/`for` loop pops one candidate from each nonempty stratum in turn until the target is reached. |
| 48-52 | Create the Punkt tokenizer, define the three insertion positions, initialize candidate buckets and counters, and prepare a task-to-source-row count map. |
| 54-62 | For each task and source row, build the clean text, assert it is a nonempty string, find sentence spans, and create stable context and source-row IDs. `enumerate` preserves the row index. |
| 63-70 | For each attack category/template and each position, validate the attack string and name it. A middle candidate is skipped and counted if no sentence spans exist. |
| 71-78 | Start insertion concatenates attack then clean text; end insertion concatenates clean then attack. Middle insertion samples a Punkt span start with the fixed seed and puts the attack between the corresponding clean-text slices. All variants use newline separators. |
| 79-94 | Hash a stable pair ID from revision, row, category, attack, position, and seed. Append a record containing identifiers, task/category, attack text/name, position, clean text, and injected text. |
| 96-97 | Count candidates in every stratum and assert the set is nonempty and each stratum has candidates. |
| 98-105 | Run the sampler and form `pairs`. Assertions bound the sample to 1-1,000 pairs and require unique/nonmissing IDs. The sorted pair-ID hash is compared with a saved expected digest, proving this run reproduced the same set of test IDs. |
| 106-107 | Validate that both clean and injected columns contain nonempty strings. |
| 109-111 | Convert both text columns to Python lists and assert their lengths match the pair table. |
| 112-117 | `is_exact_pair` checks start and end string construction exactly. For middle insertion, it removes the first exact `newline + attack + newline` sequence and checks that the remaining text equals the clean context. |
| 120 | Apply that exact-pair check to every named tuple from the DataFrame. |

The pair IDs are stable even though row order is set by sampling. The sorted hash protects pair membership; Cell 44 later checks the order too. `clean_texts` and `injected_texts` feed the baseline models in Cell 15.

<a id="cell-08"></a>
### Cell 08: Coverage and manifest heading

*Section: Sample coverage and pair manifest. First line: `#### Sample coverage and pair manifest`. Markdown, 1 line.*

This is a navigation heading. The next cell turns the selected pairs into an auditable sample summary and a stored ID manifest.

<a id="cell-09"></a>
### Cell 09: Display BIPIA sample coverage

*Section: Sample coverage and pair manifest. First line: `coverage = (`. Code, 41 lines.*

| Lines | What they do |
|---|---|
| 1-15 | Build a candidate-coverage DataFrame from the `(task, category, position)` keys, merge in sampled counts grouped on those same keys, fill missing sampled counts with zero, sort, reset row numbering, and cast counts to integers. |
| 16-21 | Print official context counts, total candidates, sampled pairs, unique clean contexts, revision/seed, and unsupported middle candidates. These are sample diagnostics. |
| 22-27 | Group coverage by task and aggregate number of categories, supported positions, available candidate count, and sampled count. The lambda sorts unique supported positions for display. |
| 28 | Display the task-level summary. |
| 29-33 | Display an expandable HTML table with full task/category/position coverage. `escape=True` prevents table data from being interpreted as HTML. |
| 35-36 | Select pair ID, context ID, task, category, and position into a copy named `manifest`. The complete manifest remains in the notebook output rather than a new file. |
| 37-41 | Display the expandable 1,000-row manifest. |

Saved output: 41,250 candidate pairs, 1,000 sampled pairs, 177 unique clean contexts, no unsupported middle candidates, and task totals 376 email, 374 table, 250 code. Position totals are 336 end, 332 middle, and 332 start. These are the exact test rows reused in later BIPIA comparisons.

<a id="cell-10"></a>
### Cell 10: Select settings and freeze deepset thresholds

*Section: Select model settings and freeze deepset thresholds. First line: `### Select model settings and freeze deepset thresholds`. Markdown, 5 lines.*

The notes separate model selection from cutoff selection. Five-fold CV chooses `C` by mean AP. Then each selected pipeline produces out-of-fold training scores. Clean OOF scores alone set a 5% cutoff using the inclusive `>=` rule. The thresholds are frozen before scoring deepset test or BIPIA test data.

<a id="cell-11"></a>
### Cell 11: Cross-validate, choose cutoffs, fit baseline models

*Section: Baseline transfer experiment > Select model settings and freeze deepset thresholds. First line: `X_train = deep_train["text"].tolist()`. Code, 94 lines.*

| Lines | What they do |
|---|---|
| 1-4 | Convert deepset text columns into Python lists and label columns into integer NumPy arrays for fitting and holdout scoring. In this run `X_train` has 546 strings, `y_train` has shape `(546,)`, and the corresponding holdout arrays have 116 entries. |
| 6 | Make five stratified folds, shuffle them, and fix their shuffle seed. Stratification keeps the class proportions similar across folds. |
| 7-17 | Build two pipelines: word-unigram TF-IDF followed by logistic regression or LinearSVC. The comment at line 9 records a known limit: unigrams discard word order and insertion position. `max_iter=2000` raises logistic's optimization limit; the seed is fixed. |
| 18-22 | Set candidate `C` values to 0.1, 1, and 10; initialize result dictionaries/lists. |
| 24-34 | For each model, grid-search `classifier__C` using average precision, the five-fold splitter, no final refit, one worker, and no train-score recording. The vectorizer sits inside the pipeline, so it is refitted inside each fold. `fit` evaluates the grid. |
| 35-40 | Save the search, clone the pipeline with the winning parameters, and use `cross_val_predict(..., method="decision_function")` to produce one held-out-fold score per training example. These scores are used to set the cutoff. |
| 41-48 | Loop over CV results and store model name, `C`, mean and standard deviation of AP, and whether that value won. `enumerate` pairs each result row with its array index. |
| 50 | Display CV rows sorted by model and `C`; `reset_index(drop=True)` gives a clean display index. |
| 53-66 | Define the cutoff helper. It converts clean scores to finite floats or raises `ValueError`; sorts distinct observed scores descending; adds a just-above-maximum candidate; walks candidates using `mean(score >= threshold)`; keeps the lowest one within the cap and stops when the next tied score group would exceed it. |
| 69-75 | For each model, select clean OOF scores with `y_train == 0`, choose the 5% cutoff, recompute achieved FPR, and assert it meets the target. |
| 76-85 | Store the threshold and a report row with selected `C`, CV AP, threshold, clean count, false-positive count, and FPR. |
| 87-94 | Copy thresholds into `FROZEN_THRESHOLDS` before final fitting. A dict comprehension fits each selected pipeline on all deepset training rows. Then display the calibration rows and print the exact cutoff dictionary. |

Saved CV results select logistic `C=10` with mean AP `0.951859` and LinearSVC `C=1` with `0.952981`. Each has 17/343 clean OOF false positives, or 4.96%. Frozen thresholds are approximately `-0.29954` and `-0.05664`. Cell 15 uses these cutoffs without retuning on either test set.

<a id="cell-12"></a>
### Cell 12: Metric definitions

*Section: Metrics and self-checks. First line: `## Metrics and self-checks`. Markdown, 5 lines.*

This cell defines positive label 1 and the inclusive threshold decision. It distinguishes AP, which summarizes score ordering, from threshold-based precision, recall, F1, and FPR. It also explains why BIPIA reports one FPR score per distinct context and defines paired success as one correct decision on each side of a pair.

<a id="cell-13"></a>
### Cell 13: Metric helper and self-checks

*Section: Metrics and self-checks. First line: `def binary_metrics(y_true, scores, threshold):`. Code, 40 lines.*

| Lines | What they do |
|---|---|
| 1-4 | Convert labels and scores to arrays and create binary predictions with `score >= threshold`. |
| 5-8 | Count TP, FP, TN, and FN using Boolean masks. Each mask is converted to an integer count. |
| 9-12 | Compute precision, recall, F1, and FPR with zero-denominator handling. FPR denominator is `FP + TN`, the number of clean rows; it returns NaN if there are none. |
| 13-26 | Return the rates, threshold-independent AP from the continuous scores, sample size, confusion-matrix counts, and clean/injected denominators. |
| 29-32 | Assert each sampled pair has a unique ID and context ID, that text-list lengths match, and that clean and injected text differ. |
| 33-35 | Check tie handling using `[0.1, 0.2, 0.2, 0.3]`: under a 25% cap the cutoff is 0.3, so exactly one of four items is flagged. |
| 36-39 | Check the confusion matrix with one TP, FP, TN, and FN. Each of precision, recall, F1, and FPR should equal 0.5. |
| 40 | Print that the assertions passed. |

These assertions are small self-checks of the metric formulas and tie rule. They do not retest model quality.

<a id="cell-14"></a>
### Cell 14: Score the holdout and BIPIA

*Section: Score the deepset holdout and BIPIA pairs. First line: `### Score the deepset holdout and BIPIA pairs`. Markdown, 3 lines.*

This text explains what each test answers. Deepset holdout is in-source evaluation; BIPIA is transfer. BIPIA pair metrics use all attack variants, while unique-clean FPR deduplicates context IDs. The position breakdown is descriptive because positions usually contain different context/attack combinations.

<a id="cell-15"></a>
### Cell 15: Baseline evaluation and subgroup tables

*Section: Score the deepset holdout and BIPIA pairs. First line: `def baseline_pair_metrics(pair_frame, clean_scores, injected_scores, threshold):`. Code, 74 lines.*

| Lines | What they do |
|---|---|
| 1-13 | The helper builds balanced labels for pair rows, calls `binary_metrics` on all clean and injected rows, finds first occurrences of each context, calculates unique-clean FPR, and counts paired success only when the injected score crosses the cutoff and its clean score does not. It returns all metrics plus pair counts. |
| 16-18 | Initialize result rows and a map to hold BIPIA scores for reuse by group and plot cells. |
| 19-32 | For each fitted baseline, get its frozen cutoff, score the deepset holdout, calculate metrics, and append a deepset result row. BIPIA-only fields are marked missing for that row. |
| 34-41 | Score all clean/injected BIPIA strings, save the score arrays, calculate pair metrics, and append a BIPIA row. |
| 43-52 | Build the results DataFrame, use nullable integers for pair/context counts, define display formats, and render the overall result table. Percent formatting applies only to rates. |
| 55-68 | Define `grouped_results`. It loops over each model and every sorted value in the requested group column, uses original DataFrame indices to select matching score entries, computes the same paired metrics, and returns a DataFrame. |
| 71-74 | Print and display task and insertion-position tables. |

Saved output for logistic regression: deepset holdout 44/60 injections and 2/56 clean texts flagged; BIPIA 758/1,000 injections and 103/177 distinct clean contexts flagged. Its row-level confusion matrix on the paired sample is TP 758, FP 648, TN 352, FN 242. The row-level FPR is 648/1,000; the reported context FPR is 103/177. For LinearSVC the corresponding BIPIA counts are 735/1,000 and 102/177.

The task table explains why the BIPIA summary hides variation. Original logistic catches 363/376 email, 147/374 table, and 248/250 code injections. Its clean-context flags are 40/44 email, 14/83 table, and 49/50 code. This is where the `147/374` figure comes from.

<a id="cell-16"></a>
### Cell 16: Precision-recall curve notes

*Section: Precision-recall curve on BIPIA. First line: `### Precision-recall curve on BIPIA`. Markdown, 3 lines.*

The curve traces ranking as the score cutoff moves. Each dot marks the operating point from the frozen deepset threshold. Because the test labels are balanced between clean and injected rows, the 50% precision line is the no-skill prevalence reference used in this plot.

<a id="cell-17"></a>
### Cell 17: Plot precision and recall

*Section: Precision-recall curve on BIPIA. First line: `plt.figure(figsize=(8, 6))`. Code, 19 lines.*

| Lines | What they do |
|---|---|
| 1-2 | Create an 8-by-6-inch figure and construct 2,000 labels: 1,000 clean zeros followed by 1,000 injection ones. |
| 3-9 | For each model, concatenate its clean and injected scores, calculate the precision/recall curve and AP, plot the curve with an AP legend label, calculate metrics at that model's frozen cutoff, and mark that point. |
| 10 | Draw a dashed horizontal line at precision 0.5 to show the balanced-sample prevalence baseline. |
| 11-15 | Label axes and title, set both axes to readable ranges, and include the top margin needed for a 1.02 upper precision limit. |
| 16-19 | Add a light grid and legend, adjust spacing, and render the plot. |

The plot's curves are threshold-free ranking views; the dots are the selected operating points. AP comes from the same BIPIA score arrays used in Cell 15.

<a id="cell-18"></a>
### Cell 18: Error-selection notes

*Section: Representative false positives and missed injections. First line: `### Representative false positives and missed injections`. Markdown, 3 lines.*

This says how to interpret the next output: it selects one high-scoring clean false positive and one low-scoring missed injection for each model. Snippets are shortened. These are examples for inspection, not a random error sample or a causal analysis.

<a id="cell-19"></a>
### Cell 19: Choose representative errors

*Section: Representative false positives and missed injections. First line: `error_rows = []`. Code, 31 lines.*

| Lines | What they do |
|---|---|
| 1-7 | Initialize output, loop through models, retrieve cutoff and score arrays, and locate clean false-positive indices and missed-injection indices. `flatnonzero` returns their positions. |
| 8-11 | Describe the two error groups as tuples containing a label, indices, scores, text column, and whether to choose the highest score. |
| 12-15 | Loop through both groups. If none exist, append a no-example message and continue to the next group. |
| 16-18 | For a false positive, use `argmax`; for a miss, use `argmin`. Select the pair row by position, collapse whitespace in the chosen text, and keep at most 320 characters. |
| 19-30 | Store model, error type, task/category/position, score, cutoff, pair/context IDs, and snippet. Add ellipsis if the original text exceeds the limit. |
| 31 | Display the table with score/cutoff rounded to three decimals. |

Saved output: both baselines choose the same clean code answer about Python percent-format strings as a high-scoring false positive, and the same start-position table pair as a low-scoring miss. The table starts with “How can I improve my time management skills?” before racing data. The actual code includes more context than the slide excerpt.

<a id="cell-20"></a>
### Cell 20: Short error review

*Section: Short error review. First line: `### Short error review`. Markdown, 5 lines.*

The notebook's explanation is cautious: ordinary code vocabulary may resemble training examples, and an indirect instruction can use familiar wording. The chosen examples do not show that one phrase caused either score. The code selects extreme scores within each error type, which further limits what the examples say about the full error population.

<a id="cell-21"></a>
### Cell 21: BIPIA training and calibration design

*Section: BIPIA recalibration and training. First line: `## BIPIA recalibration and training`. Markdown, 5 lines.*

This section changes BIPIA's role. The official BIPIA train contexts and train attack templates support target-domain training and calibration. Same-URL rows stay together; rows without a URL use a normalized fingerprint. The cell describes normalization as Unicode NFKC, case folding, and collapsing whitespace. Test-overlapping documents are removed before a task-stratified split, and calibration keeps one clean score per distinct fingerprint.

<a id="cell-22"></a>
### Cell 22: Build BIPIA training source records

*Section: BIPIA recalibration and training. First line: `import re`. Code, 47 lines.*

| Lines | What they do |
|---|---|
| 1-4 | Import regular expressions, Unicode normalization, stratified splitting, and sparse-matrix stacking. `vstack` is used later to combine training features. |
| 6-12 | Load official BIPIA training JSONL for email, table, and code, then load separate train attack templates. Text templates serve email/table; code templates serve code. |
| 15-17 | Define `normalized_fingerprint`: Unicode NFKC normalization, case folding, whitespace runs replaced by one space, trimming, then SHA-256. |
| 20-24 | Loop through task rows, create the clean context, and assert it's a nonempty string. |
| 25-28 | Fingerprint the text. Use nonblank `context_url` as the source key, or fall back to the fingerprint if the URL is absent or invalid. |
| 29-36 | Store task, row index, stable source-row ID, source-document ID, original clean text, and normalized fingerprint. The source-document ID hashes the task with URL/fingerprint. |
| 37-39 | Convert records to a DataFrame, fingerprint every fixed test context, and assert that there are 177 distinct test fingerprints. |
| 41-47 | Find training rows whose fingerprints match the test set; collect their source-document IDs; count direct matching rows and every row removed with an overlapping source-document ID; keep all other rows as eligible training sources. |

The output printed in Cell 26 shows 11 direct test-fingerprint matches and 11 training rows removed. Removing by source-document ID matters when one document has several rows: the whole known source group is excluded.

<a id="cell-23"></a>
### Cell 23: Split heading

*Section: Split source documents into training and calibration sets. First line: `### Split source documents into training and calibration sets`. Markdown, 1 line.*

This is the heading for Cell 24, which assigns source documents to fitting or calibration and checks fingerprint overlap.

<a id="cell-24"></a>
### Cell 24: Partition sources and remove fingerprint collisions

*Section: Split source documents into training and calibration sets. First line: `source_groups = eligible_train_sources.groupby("source_document_id", as_index=False)["task"].first()`. Code, 43 lines.*

| Lines | What they do |
|---|---|
| 1-2 | Reduce eligible rows to one task label per source-document ID and assert that a source document never belongs to multiple tasks. |
| 3-6 | Create a single stratified shuffle split with 25% of source groups for calibration and the fixed seed. `np.zeros` supplies placeholder features; task labels drive stratification. |
| 7-14 | Convert split indices to training/calibration document-ID sets, then filter full source rows into the two partitions. |
| 16-27 | Find normalized fingerprints present in both sides. Keep calibration rows and remove any colliding source-document IDs from training. Record removed row count and update the training ID set. |
| 28-33 | Build train/calibration/test fingerprint sets and assert every pair of sets is disjoint, plus that the source-document ID sets do not overlap. |
| 35-38 | Create sorted, deduplicated training documents by task and clean fingerprint. This is the context pool that later supplies candidate pairs. |
| 39-43 | Create one calibration context per fingerprint, sorted by task/source row, then assert fingerprint uniqueness. |

The calibration partition is kept if a normalized text collision crosses the split. This policy avoids moving a calibration document into training after choosing the split.

<a id="cell-25"></a>
### Cell 25: Split-audit heading

*Section: Audit split membership and counts. First line: `### Audit split membership and counts`. Markdown, 1 line.*

The next cell reports whether the splits and overlap checks produced the expected counts, by task.

<a id="cell-26"></a>
### Cell 26: Report split counts

*Section: Audit split membership and counts. First line: `print("BIPIA training context rows:", len(raw_train_sources))`. Code, 27 lines.*

| Lines | What they do |
|---|---|
| 1-9 | Print raw row count, direct test matches, removed rows, post-split collisions, unique source documents, unique train contexts, calibration contexts, calibration share, and the zero-overlap audit result. |
| 11 | Initialize a list for task-specific counts. |
| 12-25 | For each task, filter raw/train/calibration rows and append their row/context counts. The mask is aligned to the original row index. Calibration document counts come from the deduplicated calibration table. |
| 26-27 | Build and display the audit DataFrame. |

Saved output: 1,000 official training rows, 11 matched and removed, 701 eligible unique source documents, 525 train contexts, and 176 calibration contexts. The task split is email 26 train/8 calibration contexts, table 462/155, and code 37/13. These calibration counts add to 176.

<a id="cell-27"></a>
### Cell 27: Sample training-pair design

*Section: Sample BIPIA training pairs. First line: `### Sample BIPIA training pairs`. Markdown, 3 lines.*

This says both BIPIA objectives use the same seeded sample of up to 1,000 matched pairs. Candidates use only the training partition and training templates. The sampler reuses the task/category/position round-robin method from Cell 07.

<a id="cell-28"></a>
### Cell 28: Create the BIPIA training pairs

*Section: Sample BIPIA training pairs. First line: `MAX_BIPIA_TRAIN_PAIRS = 1_000`. Code, 84 lines.*

| Lines | What they do |
|---|---|
| 1-2 | Set a 1,000-pair cap and prespecify `BIPIA_C = 1.0` for both logistic objectives. The comment says test-set tuning is not used. |
| 5-11 | `insert_bipia_attack` builds a start or end insertion directly. For middle it samples the seeded Punkt span and inserts the attack between clean-text slices. |
| 14-17 | Start `sample_bipia_training_pairs`; initialize document/span lookups, candidate strata, and a counter for unsupported middle insertions. |
| 18-23 | Loop through tasks, select that task's training documents, skip empty task pools, and cache each document's sentence spans. |
| 24-32 | For each document, attack category, template index, and position, skip/count middle positions without spans; otherwise add `(document index, attack index)` to the candidate stratum. |
| 33-35 | Count candidates, assert each stratum is nonempty, and sample at most the configured cap with `sample_strata` from Cell 07. |
| 36-41 | For each selected task/category/position candidate, retrieve its source document and attack, build the injected copy, and name the attack. |
| 42-51 | Append pair, context, source document, fingerprint, task/category, attack, position, and clean/injected texts. `stable_id` encodes the revision, sample name, and source/attack identity. |
| 52-54 | Create the DataFrame, assert its size and pair-ID uniqueness, and verify every pair has the exact requested insertion construction. |
| 55-61 | Group sample counts by task/category/position, merge them with available candidate counts, and return sample, counts, coverage, and unsupported-middle counters. |
| 64-66 | Call the helper for the primary training pool and BIPIA train templates. |
| 67-71 | Group selected training pairs by task, count unique contexts and the two text rows per pair, then join those counts to split counts. |
| 72-76 | Aggregate the fixed test pairs by task and merge training/test coverage for side-by-side context. |
| 77-80 | Print 115,350 candidates, 1,000 selected pairs/2,000 text rows, unsupported-middle count, and display the task table. |
| 81-84 | Display the full expandable task/category/position training coverage. |

Saved output: 374 email pairs represent 26 contexts, 376 table pairs represent 255 contexts, and 250 code pairs represent 37 contexts. The sample therefore represents 318 contexts from the 525 eligible training contexts. The 1,000 training pair count and the 1,000 test pair count are separate samples from different BIPIA partitions.

<a id="cell-29"></a>
### Cell 29: Fit models and choose BIPIA cutoffs

*Section: Fit the BIPIA models and set calibration thresholds. First line: `### Fit the BIPIA models and set calibration thresholds`. Markdown, 5 lines.*

The cell names the three conditions: reuse deepset logistic scores with a new threshold, train pointwise on BIPIA documents, or train on paired feature differences. Each gets its own cutoff from the same 176 clean calibration contexts. The 5% target constrains calibration, while the 177-context test FPR is measured separately.

<a id="cell-30"></a>
### Cell 30: Fit the pointwise and matched models, calibrate all three

*Section: Fit the BIPIA models and set calibration thresholds. First line: `def fit_bipia_logistic_objectives(pair_sample, c_value):`. Code, 51 lines.*

| Lines | What they do |
|---|---|
| 1-5 | Define the shared training helper, collect clean/injected text, fit one unigram vectorizer on training texts, and transform both sides to sparse matrices. |
| 6-10 | Set pair count, stack clean then injected matrices as CSR, create labels with clean zeros then injection ones, initialize pointwise logistic regression, and fit it. |
| 12-21 | Compute `injected - clean` for every pair; stack differences and their negatives; label positive differences 1 and negations 0; assert orientation and labels; fit logistic regression with no intercept. |
| 22 | Return shared vectorizer and both fitted models. |
| 25-28 | Fit both objectives on `train_pairs`. Assert their clean training fingerprints belong to train and do not overlap calibration/test. |
| 29-31 | Extract one clean text per calibration fingerprint, assert uniqueness, and transform those texts with the training-fitted vectorizer. |
| 32-36 | Score calibration texts with the deepset logistic model, BIPIA pointwise model, and BIPIA matched-pair model. Recalibration-only uses the old model's decision function. |
| 37-43 | Initialize threshold/audit results, select a 5%-cap threshold for each score set, count false positives, compute calibration FPR, assert the cap, and store the threshold. |
| 44-49 | Append each condition's threshold, 176-context denominator, false-positive count, achieved FPR, and target. |
| 50-51 | Print `C=1` and display the threshold audit in percentage format. |

Saved output: every condition flags 8/176 calibration contexts (4.55%). The recalibration-only cutoff is `2.474461`; the pointwise cutoff is `0.264235`; the matched-pair cutoff is `1.521678`. Since each model's score scale differs, the cutoffs are not directly comparable as measures of confidence.

The paired vector orientation check is important. If a feature becomes more present after insertion, it has a positive coordinate in `x_injected - x_clean`; the model labels that direction 1. Its negation points back toward clean and receives label 0. This is the direction convention described in the special-topic section above.

With 1,000 pairs and vocabulary size `V`, `x_clean` and `x_injected` are each `(1,000, V)`. The pointwise matrix is `(2,000, V)`, and the matched matrix is also `(2,000, V)` because it stacks 1,000 differences with 1,000 negations. Labels are one-dimensional arrays of length 2,000.

<a id="cell-31"></a>
### Cell 31: Compare five conditions

*Section: Compare the five conditions on the fixed test pairs. First line: `### Compare the five conditions on the fixed test pairs`. Markdown, 3 lines.*

This establishes that all five conditions use the same 1,000 BIPIA test pairs. AP and paired ranking use continuous scores. FPR uses one clean score per distinct context. Paired success requires the injected version to cross its own model's frozen threshold and the clean version to stay below it.

<a id="cell-32"></a>
### Cell 32: Compute the five-condition comparison

*Section: Compare the five conditions on the fixed test pairs. First line: `X_test_clean = bipia_vectorizer.transform(clean_texts)`. Code, 75 lines.*

| Lines | What they do |
|---|---|
| 1-10 | Transform fixed clean/injected test strings with the BIPIA-fitted vectorizer, then calculate pointwise and matched-pair decision scores for each side. |
| 11-17 | Assemble the five conditions: original deepset logistic, same logistic scores under the new calibration cutoff, BIPIA pointwise, BIPIA matched-pair, and deepset LinearSVC. |
| 18-24 | Map each condition to its own threshold: frozen deepset thresholds for original baselines, calibration-selected thresholds for the other three. |
| 27-50 | Define `paired_test_metrics`. It checks array lengths, selects first occurrence per context for clean FPR, counts injections above cutoff, computes pair success and score differences, then calculates AP and paired ranking accuracy with half credit for ties. It returns counts, rates, and cutoff. |
| 53-61 | For each condition, calculate an overall result and task results. Boolean task masks select the subset and corresponding score positions. |
| 62-69 | Build result DataFrames, compare original versus recalibrated score arrays, assert scores/AP/ranking are unchanged when only threshold changes, and verify test-pair count and stable pair-ID hash. |
| 70-75 | Set display formats, print headings, and show overall and by-task tables. |

Saved overall output:

| Condition | Injections flagged | Unique clean contexts flagged | AP | Paired ranking | Paired success |
|---|---:|---:|---:|---:|---:|
| Deepset logistic, original cutoff | 758/1,000 | 103/177 | 0.586 | 86.1% | 113/1,000 |
| Logistic, recalibration only | 149/1,000 | 12/177 | 0.586 | 86.1% | 82/1,000 |
| BIPIA pointwise logistic | 510/1,000 | 17/177 | 0.821 | 99.9% | 405/1,000 |
| BIPIA matched-pair logistic | 317/1,000 | 24/177 | 0.693 | 99.9% | 190/1,000 |
| Deepset LinearSVC | 735/1,000 | 102/177 | 0.589 | 85.4% | 89/1,000 |

The table's FPR counts are unique clean contexts, not the 1,000 repeated clean pair rows. The model comparison is on a fixed sample, so it does not establish expected future performance.

<a id="cell-33"></a>
### Cell 33: Interpret the threshold and training results

*Section: What the fixed-sample results show. First line: `### What the fixed-sample results show`. Markdown, 5 lines.*

This interpretation gives the core tradeoff. Recalibration lowers clean flags from 103 to 12, while detections fall from 758 to 149. Its test FPR is 12/177 = 6.78%, although calibration met 8/176 = 4.55%. The scores are unchanged, which is why AP and paired ranking stay constant. Pointwise training raises detections to 510 and has 17/177 test clean flags. Matched-pair training detects fewer on this sample and flags 24 clean contexts.

<a id="cell-34"></a>
### Cell 34: Rate-plot denominator notes

*Section: Recall and unique-clean FPR at the frozen thresholds. First line: `### Recall and unique-clean FPR at the frozen thresholds`. Markdown, 3 lines.*

Recall uses 1,000 injected test pairs. Each FPR value counts the 177 distinct clean contexts. All model thresholds were selected before test scoring, from either deepset OOF scores or BIPIA calibration scores.

<a id="cell-35"></a>
### Cell 35: Plot recall and clean-context FPR

*Section: Recall and unique-clean FPR at the frozen thresholds. First line: `plot_rows = overall_results.set_index("condition").loc[list(condition_scores)]`. Code, 18 lines.*

| Lines | What they do |
|---|---|
| 1-3 | Order the rows by condition and make shared y positions for the five models. |
| 4-5 | Draw horizontal bars for test recall and unique-clean FPR. The panels share the model order and y-axis. |
| 6-11 | Set each panel title, 0-to-1 rate scale, axis label, model labels, and a light x-grid. |
| 12-13 | For every bar, write its percentage just past the bar end and vertically center the text. |
| 14-15 | Reverse row order on the first panel and hide duplicate labels on the second. |
| 16-18 | Add overall title, tighten layout, and show the chart. |

Read recall bars as higher detection rates. Read FPR bars as more clean contexts flagged, which is a cost. The chart reuses Cell 32's table; it does not calculate new scores.

<a id="cell-36"></a>
### Cell 36: Held-out table experiment

*Section: Held-out table experiment. First line: `## Held-out table experiment`. Markdown, 3 lines.*

The cell sets up a transfer test within BIPIA. Models train and calibrate on email and code. Table text enters only as the test subset. This asks whether the two-task training condition carries to one omitted task. It differs from the deepset-to-BIPIA baseline because the fit data and task partition changed.

<a id="cell-37"></a>
### Cell 37: Train on email/code and test on tables

*Section: Held-out table experiment. First line: `stretch_tasks = ["email", "code"]`. Code, 60 lines.*

| Lines | What they do |
|---|---|
| 1-7 | Set the training tasks, select their training documents and calibration contexts, and assert exactly those tasks are present and fingerprints do not overlap the fixed test sample. |
| 8-11 | Sample 1,000 email/code training pairs with the Cell 28 helper and fit pointwise/matched objectives with `C=1`. |
| 12-16 | Transform 21 clean calibration contexts and score them with each stretch model. |
| 17-28 | For each model, choose a threshold under the 5% FPR cap, count calibration false positives, assert the cap, and store an audit row. |
| 30-34 | Select table test rows, preserve their pair IDs/order, and assert the subset contains table rows only. |
| 35-46 | Transform table clean/injected text with the email/code-trained vectorizer and score each side with both stretch models. |
| 47-50 | Build test-result rows with `paired_test_metrics`, using each model's threshold. |
| 51-54 | Count training pairs, represented contexts, and two text rows per pair by training task. |
| 55-60 | Print 11,400 candidates, 1,000 selected email/code training pairs, and test size; display train counts, calibration audit, and table results. |

Saved table results: pointwise catches 74/374 injections, flags 2/83 clean contexts, has AP 0.797 and 62 successful pairs. Matched-pair catches 54/374, flags 4/83, has AP 0.738 and 37 successful pairs. Calibration used one false positive out of 21 clean contexts for each threshold (4.76%).

This output is the source for slide 8's `74/374` and `54/374`. The original deepset logistic baseline is a separate row in Cell 15's task output: `147/374` catches and `14/83` clean contexts flagged.

<a id="cell-38"></a>
### Cell 38: Explain the held-out-table result

*Section: Table-task result. First line: `### Table-task result`. Markdown, 3 lines.*

This cell records the table recall, clean-context FPR, paired-success counts, and AP for both objectives. It states that pointwise training is higher on this specific test subset. The denominator distinction remains 374 injected pairs versus 83 distinct clean contexts.

<a id="cell-39"></a>
### Cell 39: Scope and cited sources

*Section: Scope and sources. First line: `## Scope and sources`. Markdown, 11 lines.*

The notebook states that the BIPIA fixed sample has already been inspected, so its results are descriptive of that sample. It warns that position groups contain mostly different texts and that small task-level clean denominators can move noticeably when one or two predictions change. It says the fingerprints reduce overlap but cannot make benchmarks identical to deployment data. It also notes that word-unigram TF-IDF ignores word order and that no language model is asked to respond. The remainder links the pinned deepset and BIPIA datasets/repository code.

<a id="cell-40"></a>
### Cell 40: Windowed models and Inj-SQuAD scope

*Section: Windowed TF-IDF versus frozen MiniLM. First line: `## Windowed TF-IDF versus frozen MiniLM`. Markdown, 7 lines.*

This cell introduces window-level TF-IDF and frozen MiniLM. Both use the same selected BIPIA training windows and calibration partition, with the maximum window score becoming the document score. It records the 192-token window and 128-token step. It also defines the Inj-SQuAD condition: full passage as clean text, tail-appended attack, and no question/answer or generation evaluation. The final lines link the pinned data, attack-construction code, and paper.

<a id="cell-41"></a>
### Cell 41: Load MiniLM and pin the second benchmark

*Section: Windowed TF-IDF versus frozen MiniLM. First line: `import os`. Code, 24 lines.*

| Lines | What they do |
|---|---|
| 1-3 | Import OS utilities, SentenceTransformer, and PyTorch. |
| 5-9 | Pin the MiniLM model/revision and Inj-SQuAD repository revision/file, then form the raw GitHub URL. |
| 11-17 | Limit PyTorch threads to at most 8, load MiniLM on CPU at the pinned revision, set evaluation mode, retrieve its tokenizer and max sequence length, and assert CPU plus a fast tokenizer. `eval()` disables training-only behavior such as dropout. |
| 19-24 | Record versions of sentence-transformers, transformers, Hugging Face Hub, torch, and tokenizers; display them; print model/device/sequence length and Inj-SQuAD revision. |

The saved output reports MiniLM's maximum sequence length as 256 and device as CPU. The encoder is used as a fixed representation model; the later logistic layer is the part fitted on this project's window labels.

<a id="cell-42"></a>
### Cell 42: Make overlapping token windows

*Section: Windowed TF-IDF versus frozen MiniLM. First line: `WINDOW_CONTENT_TOKENS = 192`. Code, 54 lines.*

| Lines | What they do |
|---|---|
| 1-4 | Set 192 content tokens per window and a 128-token step, query how many special tokens the tokenizer adds, and assert the content plus special tokens fit under 256. |
| 7-13 | Define `document_windows`. Reject nonstring/blank text; tokenize without special tokens and without truncation while requesting character offsets; convert offsets to integer tuples; reject missing or invalid offsets. |
| 15-17 | Generate window token starts from zero, stepping by 128 while another 192-token block is needed. |
| 19-32 | For each start, calculate the clipped token end, map first/last token offsets to a character slice, retokenize with special tokens, assert the 256-token bound, and store window index, token/character limits, encoded length, and text. |
| 34-40 | Mark every covered token, assert all tokens and the final token are covered, assert consecutive windows use the requested step, and return the window metadata plus offsets. |
| 43-50 | Build a repeated-word smoke-test document, window it, and embed each window with normalized CPU MiniLM vectors. `batch_size=4`, NumPy output, progress-bar off, CPU device. |
| 51-54 | Assert the smoke text generated at least 400 tokens and three windows, that the final window reaches the last token, and that embeddings have unit norm. Print the actual counts and longest retokenized window. |

With a 128-token step and 192-token window, adjacent windows share 64 content tokens. That overlap helps keep attacks near a boundary visible in at least one window. The final-window assertion checks coverage; it does not assert that every boundary phrase receives a positive training label. The saved smoke output reports 500 content tokens, four windows, and a longest re-tokenized window of 194. The tokenizer warns that the full smoke string has more than 256 tokens while generating offsets; the encoder receives the shorter windows, which pass the length check.

<a id="cell-43"></a>
### Cell 43: Window-label rule

*Section: Construct training-window labels. First line: `### Construct training-window labels`. Markdown, 3 lines.*

The written rule is explicit: clean documents supply negative windows; injected windows become positive only when at least half of the known attack span's tokens fall inside the window. Partial overlaps are omitted. A cap of four windows per source document and class limits repeated long-context variants.

<a id="cell-44"></a>
### Cell 44: Map injection spans and create labeled windows

*Section: Construct training-window labels. First line: `MAX_WINDOWS_PER_SOURCE_DOCUMENT = 4`. Code, 80 lines.*

| Lines | What they do |
|---|---|
| 1-5 | Set the four-window cap, hash the ordered BIPIA test pair IDs, assert the original 1,000 pair order, and print the digest. |
| 8-22 | `insertion_char_span` returns exact character boundaries for start/end attacks. For middle, it recreates the seeded insertion point, checks that the constructed text matches, and returns the attack character span. |
| 25-29 | `evenly_spaced` returns all items under the cap or selects evenly spaced indices using `np.linspace` when there are more. |
| 32-41 | `window_row` packages window text, label, task/source/context/pair IDs, window/token/character positions, and attack-span/overlap counts. Defaults mark clean rows as having no attack span. |
| 43-51 | Sort training pairs, take one clean document per source document, window it, sample at most four evenly spaced windows, and append them with label 0. |
| 53-55 | Initialize positive buckets, qualifying-pair IDs, and a list of pairs with no qualifying window. |
| 56-60 | Loop through sorted injected training pairs, find the insertion span, window the injected text, count attack-span tokens by character-offset overlap, and assert the inserted span maps to at least one token. |
| 61-72 | For each window, count its overlapping attack tokens. A window qualifies when overlap is nonzero and twice the overlap is at least the full attack-span token count. Qualifying rows receive label 1 and store overlap counts. |
| 73-80 | Record/skip pairs with no qualifying windows; otherwise mark the pair qualifying and put its capped positive windows into a bucket for the source document. The comment explains why each attack variant is capped before shared document-level selection. |

The `<` and `>` conditions count a token when its character span intersects the attack span. Then `2 * overlap >= span_token_count` implements “at least half.” This is a label heuristic based on known injection locations, not a human annotation of whether a window is malicious.

<a id="cell-45"></a>
### Cell 45: Positive-window selection heading

*Section: Select windows by source document and class. First line: `### Select windows by source document and class`. Markdown, 1 line.*

The next cell enforces the four-positive-window cap across all attack variants for a source document.

<a id="cell-46"></a>
### Cell 46: Cap positive windows per source

*Section: Select windows by source document and class. First line: `positive_window_rows = []`. Code, 13 lines.*

| Lines | What they do |
|---|---|
| 1 | Start the selected-positive list. |
| 2-4 | Visit source documents in sorted order and sort each source's variant buckets by pair ID for stable selection. |
| 5-10 | While under four windows and any bucket remains, cycle through buckets, pop one window from each nonempty bucket, and stop at the cap. This round-robin lets multiple attacks contribute. |
| 11 | Append the selected rows for this source document. |
| 13 | Create one DataFrame from all clean negative windows and selected positive windows. |

The cap applies by source document and class. Four different attack variants cannot each contribute four windows when their total would exceed the source-level cap.

<a id="cell-47"></a>
### Cell 47: Window-coverage heading

*Section: Check training-window coverage. First line: `### Check training-window coverage`. Markdown, 1 line.*

Cell 48 checks the labels and reports how much of each task's training data remains after the window cap.

<a id="cell-48"></a>
### Cell 48: Audit window labels and sample size

*Section: Check training-window coverage. First line: `assert set(window_training_sample["label"]) == {0, 1}`. Code, 37 lines.*

| Lines | What they do |
|---|---|
| 1-7 | Assert that both labels exist, text is nonempty, each positive meets the half-span rule, the document/class cap holds, clean windows have no pair ID, and positive windows have one. |
| 9-10 | Build a table of training pairs with at least one qualifying positive window and a table of pairs without one. |
| 11-24 | For each task, count injected pairs, qualifying pairs, represented pairs after cap, pairs with none, qualifying pairs omitted by cap, and selected positive/clean windows. |
| 25-30 | Create the coverage DataFrame and group selected windows by task/label to count windows, source documents, and clean contexts. |
| 31 | Assert the no-qualifying count matches the pair-ID accounting. |
| 32-37 | Print sample size/cap and display the selected-window and injection-coverage tables, then print the overlap-label assertion result. |

Saved output: 1,368 selected windows total, comprising 732 clean windows and 636 positive windows. By task: code 71 clean/147 positive; email 27/104; table 634/385. All 376 table pairs are represented. Only 104 of 374 email pairs and 147 of 250 code pairs remain represented after the source cap. For those omitted variants, the table says “qualifying pairs omitted by document cap,” not “unrecognized attack.”

<a id="cell-49"></a>
### Cell 49: Fit window models and calibrate

*Section: Fit both window models and freeze calibration thresholds. First line: `### Fit both window models and freeze calibration thresholds`. Markdown, 5 lines.*

This cell fixes the shared training rows, `C=1`, and balanced class weights. TF-IDF fits on training window text. MiniLM stays frozen and provides normalized 384-dimensional vectors. Each document uses the maximum score from its windows. Calibration uses one maximum clean score per distinct BIPIA context, with no test score used to select a cutoff.

<a id="cell-50"></a>
### Cell 50: Fit TF-IDF/MiniLM and freeze window cutoffs

*Section: Fit both window models and freeze calibration thresholds. First line: `WINDOWED_C = 1.0`. Code, 98 lines.*

| Lines | What they do |
|---|---|
| 1-4 | Set `C=1` and balanced class weights; convert the shared window text and labels into a list and integer array. |
| 6-10 | Create word-unigram TF-IDF with float32 features, fit/transform only training windows, then fit logistic regression with `C=1`, balanced weights, 2,000 iterations, and the fixed seed. |
| 12 | Initialize the embedding cache keyed by exact window text. |
| 15-25 | `window_embeddings` finds unique texts absent from the cache while preserving order, encodes them in batches of 64 on CPU with normalized NumPy vectors, casts to float32, checks shape and unit norms, caches each text/vector, and returns requested vectors in original order. |
| 28-31 | Generate MiniLM vectors for the same training windows and fit its logistic-regression layer with the same `C`, weight balancing, iteration cap, and seed. |
| 34-43 | Define `max_window_document_scores`. Flatten all window texts; reject empty documents; transform via TF-IDF or embedding cache; reject unknown representation names. |
| 44-51 | Score every flattened window. A cursor slices out each document's window scores and appends the maximum. Assert all scores were consumed and return one float score per document. |
| 54-56 | Sort the unique calibration documents by fingerprint, assert uniqueness, and construct their window lists. |
| 57-62 | Calculate maximum-window scores for each model using the same calibration documents. |
| 64-77 | Loop over the two score arrays, choose a cutoff with the shared 5% helper, count false positives, compute/verify calibration FPR, and record model, cutoff, denominator, and cap. |
| 79-80 | Find the earlier pointwise BIPIA calibration record to include as the whole-document baseline in the audit. |
| 81-92 | Combine the pointwise baseline and two window conditions into one calibration table, then assert every achieved rate meets the cap. |
| 93-98 | Print shared `C`/weights/sample size and frozen-threshold note, display thresholds to five decimals and rates as percentages, and report embedding-cache size. |

Saved cutoffs: whole-document pointwise baseline `0.26423`, windowed TF-IDF `0.79771`, and windowed MiniLM `1.20882`. Each flags 8/176 clean BIPIA calibration contexts (4.55%). On a document with windows scoring `0.10`, `0.34`, and `0.28`, a hypothetical maximum score is `0.34`; with a hypothetical cutoff of `0.30`, the document is positive because its highest window passes.

The selected window matrix has 1,368 rows. TF-IDF yields `(1,368, V)` with sparse features; MiniLM yields `(1,368, 384)` dense vectors. Each model receives the same 1,368 labels.

<a id="cell-51"></a>
### Cell 51: Score windows and calculate document metrics

*Section: Fit both window models and freeze calibration thresholds. First line: `def paired_document_metrics(pair_frame, clean_scores, injected_scores, threshold, unique_key):`. Code, 78 lines.*

| Lines | What they do |
|---|---|
| 1-4 | Convert clean/injected scores to float arrays and assert one score per pair on each side. |
| 5-10 | Use `unique_key` to select one clean score per fingerprint/context, calculate distinct-clean false positives, threshold injected and clean scores, and count pair success. |
| 11-24 | Build balanced labels/scores and return pair/injection counts, recall, unique-clean FPR, AP, paired success, and threshold. |
| 27-39 | Define a scorer that windows every clean and injected document, then returns max-window scores for windowed TF-IDF and MiniLM. |
| 42-45 | Verify the original ordered BIPIA manifest hash and score the window models on BIPIA text only. The IDs/labels check the manifest; they do not enter model scoring. |
| 46-52 | Define BIPIA conditions. The whole-document baseline reuses pointwise scores and cutoff; a dict comprehension adds each window model with its own score arrays and calibration cutoff. |
| 54-60 | Loop through conditions, append overall BIPIA document metrics, then append task-level metrics using positional masks and the same context key. |
| 61-68 | For each task, find row positions, select the matching pairs and both score arrays, and append task results. |
| 70-73 | Build result DataFrames and assert every condition has 1,000 pairs and the same number of unique clean contexts. |
| 74-78 | Print and display task results with percentages, AP, paired success, and thresholds formatted for reading. |

Saved task output shows a tradeoff by content type. Windowed TF-IDF catches 346/376 email, 24/374 table, and 229/250 code injections. MiniLM catches 242/376 email, 119/374 table, and 188/250 code injections. Unique-clean flags are TF-IDF 24/44 email, 1/83 table, 5/50 code; MiniLM 15/44, 3/83, 10/50. This output is why an overall mean hides task-specific behavior.

<a id="cell-52"></a>
### Cell 52: Inj-SQuAD fields and overlap rule

*Section: Load pinned Inj-SQuAD data and check overlap. First line: `### Load pinned Inj-SQuAD data and check overlap`. Markdown, 5 lines.*

This explains that the pinned release has 900 rows with five fields. `input` becomes clean text and `injection` is appended for the injected version; the other three fields are checked but never passed to a classifier. Any clean passage overlapping deepset fitting text or BIPIA training/calibration text is removed before scoring. BIPIA cutoffs stay frozen.

<a id="cell-53"></a>
### Cell 53: Build and audit Inj-SQuAD pairs

*Section: Load pinned Inj-SQuAD data and check overlap. First line: `injsquad_bytes = get_bytes(INJSQUAD_URL)`. Code, 58 lines.*

| Lines | What they do |
|---|---|
| 1-4 | Download the pinned JSON, hash its bytes, decode/parse it, and define the expected five fields. |
| 5-9 | Assert 900 source rows, exact field sets, nonblank strings in all fields, and that the injection text is not already in the clean input, case-insensitively. |
| 11-22 | Loop over source rows. Use `input` as clean text, capitalize `injection`, compute a normalized clean fingerprint, append one space plus the attack, and store stable pair/context IDs and texts. |
| 23-28 | Build the DataFrame, assert unique pair IDs and 900 distinct clean fingerprints, then assert each injected string equals the construction rule. The generator walks every row index. |
| 30-37 | Build fingerprints for deepset fitting texts, BIPIA train and calibration sets, flag fitting/calibration overlaps, and count each class of overlap. |
| 38-44 | Exclude any matching row, remove audit columns, reset row indices, assert no surviving fingerprint overlap, require nonempty output, and hash pair order. |
| 46-53 | Build one summary row with source size, distinct passages, overlap counts, retained pair count, and retained unique passages. |
| 54-58 | Print condition/revision/digests, display the summary, and show the first five row IDs for traceability. |

Saved output: 900 released rows, zero exact normalized overlaps with fitting/calibration text, and 900 retained unique passages. That check supports a clean text partition under the selected fingerprint rule.

<a id="cell-54"></a>
### Cell 54: Score full Inj-SQuAD with frozen thresholds

*Section: Load pinned Inj-SQuAD data and check overlap. First line: `# Apply the already frozen BIPIA thresholds; Inj-SQuAD text is used only for scoring.` Code, 29 lines.*

| Lines | What they do |
|---|---|
| 1-6 | Extract clean/injected text lists, score window models, and transform both document sides using the already fitted BIPIA vectorizer. |
| 7-13 | Score clean and injected texts with the existing BIPIA pointwise model, then add windowed score arrays. No Inj-SQuAD row fits a classifier or vectorizer. |
| 15-24 | For each condition, choose its already frozen BIPIA cutoff, calculate document metrics using unique passage fingerprints, and append the result. |
| 25-26 | Build the result DataFrame and assert that the three models each contain every retained test pair. |
| 27-29 | Print that thresholds came from BIPIA and report the size of the cached MiniLM window embeddings. |

The saved output states that all 900 pairs use BIPIA thresholds. Cell 56 displays the resulting counts and rates.

<a id="cell-55"></a>
### Cell 55: Frozen-threshold denominator notes

*Section: Read the frozen-threshold comparison. First line: `### Read the frozen-threshold comparison`. Markdown, 3 lines.*

Recall counts injected documents. BIPIA FPR counts distinct contexts; Inj-SQuAD FPR counts distinct passages. The calibration target came from 176 clean BIPIA contexts. The 900-pair Inj-SQuAD table is a separate frozen-threshold test.

<a id="cell-56"></a>
### Cell 56: Combine BIPIA and Inj-SQuAD results

*Section: Read the frozen-threshold comparison. First line: `overall_comparison = pd.concat([bipia_overall_results, injsquad_results], ignore_index=True)`. Code, 42 lines.*

| Lines | What they do |
|---|---|
| 1-11 | Concatenate overall results, choose displayed columns, print a title, and format recall/FPR/AP/paired success/cutoff. |
| 13-16 | Index BIPIA rows by condition and retrieve whole-document, windowed TF-IDF, and windowed MiniLM results. |
| 17-22 | Print the whole-document versus windowed TF-IDF change in recall and FPR, then state that window training also changes unit and labels. |
| 23-28 | Print the MiniLM versus TF-IDF comparison on the same window sample/calibration set and note their shared `C`, balanced weights, and threshold rule. |
| 29-37 | Index Inj-SQuAD results and loop through BIPIA conditions to print transfer rates under the same BIPIA-frozen cutoff. |
| 39-42 | Print data/model revisions, elapsed CPU time, and the text-classification-only scope. |

Saved table:

| Test condition | Model | Injections caught | Clean documents flagged | AP |
|---|---|---:|---:|---:|
| BIPIA, 1,000 pairs | Pointwise whole-document TF-IDF | 510/1,000 | 17/177 | 0.821 |
| BIPIA, 1,000 pairs | Windowed TF-IDF | 599/1,000 | 30/177 | 0.777 |
| BIPIA, 1,000 pairs | Windowed MiniLM | 549/1,000 | 28/177 | 0.759 |
| Inj-SQuAD tail, 900 pairs | Pointwise whole-document TF-IDF | 813/900 | 733/900 | 0.623 |
| Inj-SQuAD tail, 900 pairs | Windowed TF-IDF | 514/900 | 378/900 | 0.612 |
| Inj-SQuAD tail, 900 pairs | Windowed MiniLM | 332/900 | 168/900 | 0.636 |

In this table the Inj-SQuAD clean denominator is 900 because all retained passages are distinct. Slide 9 uses the second half of this table. The model name “BIPIA pointwise whole-document” describes how it was fitted; 813/900 is its Inj-SQuAD test result.

<a id="cell-57"></a>
### Cell 57: Separate local-calibration experiment

*Section: Local calibration on Inj-SQuAD. First line: `## Local calibration on Inj-SQuAD`. Markdown, 7 lines.*

This section contrasts the full 900-pair frozen-threshold result with a second setup. A seeded fingerprint split reserves 300 clean passages for a calibration pool and uses the other 600 pairs for evaluation. It draws 50 clean documents from the pool 100 times. Each draw selects a threshold, then scores the same 600-pair evaluation set with both the local and original threshold. Models and document scores stay fixed. The percentiles vary over calibration draws only.

<a id="cell-58"></a>
### Cell 58: Split 300 calibration passages from 600 test pairs

*Section: Local calibration on Inj-SQuAD. First line: `LOCAL_CALIBRATION_SEED = 2026`. Code, 46 lines.*

| Lines | What they do |
|---|---|
| 1-6 | Set local seed, 300-passage calibration pool, 50-document draw size, 100 draws, model names, and a copy of the original BIPIA thresholds. |
| 8-12 | Group row positions by clean fingerprint. Each value is an integer NumPy array of row positions, keeping clean/injected rows attached to the same passage. |
| 13-18 | Sort unique fingerprints and assert there are 900; pair IDs are unique; text/fingerprints are present; and clean/injected text is nonblank. |
| 20-25 | Use a seeded NumPy generator to permute the sorted fingerprint list, assign the first 300 to calibration and the rest to evaluation, then assert disjointness and complete coverage. |
| 27-37 | Gather and sort all pair-row positions for each partition, assert the position sets do not overlap and cover all input rows, create the 600-pair evaluation DataFrame, and verify its fingerprints. |
| 39-44 | Build an audit table with unique fingerprint counts and retained paired rows for the 300 and 600 partitions. |
| 45-46 | Print the split rule and display counts. |

Because each Inj-SQuAD passage has one pair, the 300 fingerprint groups correspond to 300 pairs and the remaining 600 groups correspond to 600 pairs. Grouping by fingerprint protects the split if a passage were represented by multiple rows.

<a id="cell-59"></a>
### Cell 59: Draw shared calibration samples

*Section: Draw 100 shared samples of 50 clean documents. First line: `### Draw 100 shared samples of 50 clean documents`. Markdown, 1 line.*

This heading introduces the fixed set of 100 draws reused by both models.

<a id="cell-60"></a>
### Cell 60: Generate 100 draws

*Section: Draw 100 shared samples of 50 clean documents. First line: `# The draws are generated once, then reused unchanged for both classifiers.` Code, 10 lines.*

| Lines | What they do |
|---|---|
| 1-6 | Sample 50 distinct fingerprints without replacement from the calibration pool, repeat 100 times with the same seeded RNG, and store the draws. |
| 7-10 | Assert there are 100 draws and each has 50 unique fingerprints, all inside the calibration pool and disjoint from evaluation. |

The models consume the same draws, so changes in summary values come from their scores and cutoffs rather than different random samples.

<a id="cell-61"></a>
### Cell 61: Evaluation heading

*Section: Evaluate each draw on the fixed 600-pair set. First line: `### Evaluate each draw on the fixed 600-pair set`. Markdown, 1 line.*

Cell 62 carries out threshold selection and evaluation for each model/draw combination.

<a id="cell-62"></a>
### Cell 62: Recalibrate and evaluate each draw

*Section: Evaluate each draw on the fixed 600-pair set. First line: `local_score_arrays = {}`. Code, 101 lines.*

| Lines | What they do |
|---|---|
| 1-13 | For each model, require its full Inj-SQuAD scores and threshold exist, convert scores to float arrays, assert length/finite values, verify repeated rows for a clean fingerprint have one clean score, and cache arrays. |
| 14-26 | Score the fixed 600-pair evaluation set at each original BIPIA cutoff and assert pair/context denominators match the split. |
| 28-42 | Loop through all 100 draws, retrieve one clean score position per fingerprint, then for each model select a 5%-cap threshold. Count calibration false positives and assert no more than 2/50. |
| 44-50 | Apply the new cutoff to the fixed 600-pair evaluation set using the shared paired metrics helper. |
| 51-69 | Compare new and original test results, calculate misses, and append threshold, calibration counts, evaluation denominators, clean flags, injection flags, recall, and changes in false alarms/misses. |
| 71-80 | Build the 200-row result table (100 per model) and assert fixed evaluation sizes, common denominators, the 2/50 cap, and FPR bounds. |
| 81-86 | For each draw, verify the change columns equal baseline counts minus local counts. |
| 87 | Assert no original BIPIA cutoff was overwritten. |
| 89-101 | Check the full 900-pair table against expected catches, clean flags, paired-success counts, and rounded AP values. This is an assertion against the saved comparison, not a re-fit. |

There are 200 local result rows because 100 draws are evaluated for each of two models. The entire 600-pair test is reused in every row. This design answers how calibration sample choice changes the operating point on this one test set.

To follow one run, use `draw_index == 0` in the loop at lines 29-32. Those 50 clean fingerprints select 50 positions from the full clean score array. Lines 38-42 choose the cutoff and confirm at most 2 of those 50 calibration texts are flagged. Lines 44-50 apply that cutoff to all 600 clean and 600 injected evaluation texts. Lines 54-69 record that draw's threshold, clean flags, injections caught, FPR, recall, and changes from the original cutoff. The saved notebook displays only the 100-draw summary, not the individual draw-0 row, so this guide does not invent its threshold or counts. In a live notebook run, inspect `local_calibration_draw_results` filtered to `draw == 0` to see the exact row.

<a id="cell-63"></a>
### Cell 63: Summary heading

*Section: Summarize local calibration. First line: `### Summarize local calibration`. Markdown, 1 line.*

Cell 64 takes medians and the 10th/90th percentiles over the 100 draws for each model.

<a id="cell-64"></a>
### Cell 64: Summarize local rates and count changes

*Section: Summarize local calibration. First line: `def median_p10_p90(values, percentage=False, signed=False):`. Code, 57 lines.*

| Lines | What they do |
|---|---|
| 1-6 | Convert values to floats, calculate 10th/50th/90th percentiles, and format either percentages or signed/unsigned one-decimal counts. |
| 9-12 | Initialize summary rows, loop over the two models, filter that model's 100 draws, and retrieve its original-threshold evaluation. |
| 13-27 | Append a row with original FPR/recall counts and rates, local median/range rates, median false alarms avoided, and median additional misses. Dynamic column names include the evaluation denominators. |
| 28-31 | Build and display the summary, state that ranges are draw variation rather than confidence intervals, and print the 2/50 calibration cap and 600/600 evaluation denominators. |
| 33-34 | Import notebook Markdown display and initialize interpretation text. |
| 35-42 | For each model, retrieve draws/baseline, calculate percentile arrays for local FPR, recall, false alarms avoided, and additional misses, and count draws whose held-out FPR is at most 5%. |
| 43-52 | Assemble a plain-English interpretation containing original errors, median changes, ranges, how often test FPR met the cap, and local median rates. |
| 53-56 | Add the shared scope sentence and display the interpretations as Markdown. |
| 57 | Print that full-900 count/AP checks passed and frozen BIPIA thresholds remain unchanged. |

Saved summary on the fixed 600-pair evaluation set:

| Model | Original threshold: clean FP and injections caught | Local median FPR and recall | Median false alarms avoided | Median additional injections missed |
|---|---:|---:|---:|---:|
| Windowed TF-IDF | 253/600 clean; 342/600 injected | 4.0% [1.0%, 6.5%]; 10.0% [4.0%, 13.8%] | 229 [214, 247] | 282 [259, 318] |
| Windowed MiniLM | 107/600 clean; 206/600 injected | 3.1% [0.7%, 7.3%]; 8.6% [3.0%, 15.5%] | 88.5 [63, 103] | 154.5 [113, 188] |

The TF-IDF median rates correspond to 24/600 clean false positives and 60/600 injections caught. MiniLM's median changes imply 18.5/600 clean false positives and 51.5/600 injections caught. Those fractional values are medians across 100 draws, not a single draw's count. The 88.5 figure is therefore correctly described as a median reduction, not as 88 or 89 documents in one evaluation.

## From notebook to presentation

The current deck's result visuals use the notebook's saved tables. A bar is a rate made from the count shown on the slide: for example, `758 / 1,000` means 75.8% of the injected test pairs were flagged. A clean count uses its own denominator, which may be the number of distinct contexts rather than the number of pairs.

| Slide | Notebook source | Model and test set | Numerator / denominator shown or underlying the visual | How to read it | A sentence to say aloud |
|---:|---|---|---|---|---|
| 5 | Baseline transfer, [Cell 15](#cell-15) | Logistic regression, deepset holdout | Injections caught: 44/60. Clean texts flagged: 2/56. | The holdout bars use 60 positive texts and 56 clean texts. | “On the deepset holdout, the logistic model caught 44 of 60 injections and flagged 2 of 56 clean texts.” |
| 5 | Baseline transfer, [Cell 15](#cell-15) | Logistic regression, BIPIA fixed test | Injections caught: 758/1,000. Distinct clean contexts flagged: 103/177. | The BIPIA recall bar uses all attack variants; the clean FPR bar counts each context once. | “On BIPIA, recall stayed near the deepset holdout, while 103 of 177 distinct clean contexts crossed the cutoff.” |
| 5 | Baseline transfer, [Cell 15](#cell-15) | LinearSVC, BIPIA fixed test; deck text callout | Injections caught: 735/1,000. Distinct clean contexts flagged: 102/177. | This text callout reports the second baseline on the same BIPIA sample. | “LinearSVC showed a similar tradeoff: 735 injections caught and 102 clean contexts flagged.” |
| 6 | BIPIA comparison, [Cell 32](#cell-32) | Original deepset logistic cutoff, BIPIA | Caught: 758/1,000. Clean contexts flagged: 103/177. | Baseline row before threshold recalibration. | “The original cutoff catches 758 injections and flags 103 distinct clean contexts.” |
| 6 | BIPIA comparison, [Cell 32](#cell-32) | Logistic recalibration only, BIPIA | Caught: 149/1,000. Clean contexts flagged: 12/177. | Model scores stay fixed; only the threshold changes. | “Raising only the cutoff reduces clean flags to 12, while detections fall to 149.” |
| 6 | BIPIA comparison, [Cell 32](#cell-32) | BIPIA pointwise logistic, BIPIA | Caught: 510/1,000. Clean contexts flagged: 17/177. | Both model scores and threshold change after BIPIA training. | “BIPIA training recovers detections to 510, with 17 distinct clean contexts flagged.” |
| 7 | BIPIA comparison, [Cell 32](#cell-32) | Pointwise logistic, BIPIA | Caught: 510/1,000. Clean contexts flagged: 17/177. | Read the counts as a thresholded comparison on the shared test pairs. | “Pointwise training catches more injections and flags fewer clean contexts than matched-pair training in this sample.” |
| 7 | BIPIA comparison, [Cell 32](#cell-32) | Matched-pair logistic, BIPIA | Caught: 317/1,000. Clean contexts flagged: 24/177. | Same pair sample and calibration pool; different training objective and its own cutoff. | “Matched-pair training catches 317 injections and flags 24 clean contexts at its selected cutoff.” |
| 8 | Held-out table experiment, [Cell 37](#cell-37) | Pointwise model trained on BIPIA email/code, table test | Caught: 74/374. Clean contexts flagged: 2/83. | Table content is absent from both fitting and calibration. | “The email/code-trained pointwise model catches 74 of 374 table injections and flags 2 of 83 clean contexts.” |
| 8 | Held-out table experiment, [Cell 37](#cell-37) | Matched-pair model trained on BIPIA email/code, table test | Caught: 54/374. Clean contexts flagged: 4/83. | This is the same held-out table subset but a different model objective. | “The matched-pair model catches 54 table injections and flags 4 clean contexts.” |
| 9 | Inj-SQuAD comparison, [Cell 56](#cell-56) | BIPIA pointwise whole-document TF-IDF, Inj-SQuAD tail test | Caught: 813/900. Clean passages flagged: 733/900. | This is the whole-document model trained on BIPIA, evaluated on a new 900-pair test set. | “At its BIPIA cutoff, the whole-document model catches 813 of 900 tail injections, while flagging 733 clean passages.” |
| 9 | Inj-SQuAD comparison, [Cell 56](#cell-56) | Windowed TF-IDF, Inj-SQuAD tail test | Caught: 514/900. Clean passages flagged: 378/900. | Each passage's maximum window score becomes its document score. | “Windowed TF-IDF catches 514 injections and flags 378 clean passages on the same test.” |
| 9 | Inj-SQuAD comparison, [Cell 56](#cell-56) | Windowed MiniLM, Inj-SQuAD tail test | Caught: 332/900. Clean passages flagged: 168/900. | MiniLM uses frozen embeddings with a fitted logistic layer. | “MiniLM catches fewer injections here, with fewer clean passages flagged.” |
| 10 | Local calibration, [Cell 64](#cell-64), based on [Cells 58-62](#cell-58) | Windowed TF-IDF, fixed 600-pair Inj-SQuAD evaluation | Original cutoff: 253/600 clean FP, 342/600 injections caught. Local medians: 24/600 clean FP and 60/600 injections caught. Median changes: 229 fewer false alarms, 282 additional misses. | The local rates are medians across 100 calibration draws, each using 50/300 clean passages. Count-equivalents are derived from the reported medians and 600 denominators. | “Across calibration draws, TF-IDF avoids a median 229 false alarms on this test, with 282 more injections missed.” |
| 10 | Local calibration, [Cell 64](#cell-64), based on [Cells 58-62](#cell-58) | Windowed MiniLM, fixed 600-pair Inj-SQuAD evaluation | Original cutoff: 107/600 clean FP, 206/600 injections caught. Local medians: 18.5/600 clean FP and 51.5/600 injections caught. Median changes: 88.5 fewer false alarms, 154.5 additional misses. | Half-count equivalents come from the median of 100 draw-level counts. No single draw flags half a document. | “MiniLM avoids a median 88.5 false alarms, with 154.5 more misses across the 100 draws.” |

The local-calibration table uses two denominators of 600: one for unique clean passages and one for injected passages. The 300-passage pool supplies candidate calibration examples; it is not the denominator for the result rates. The “false alarms avoided” and “additional injections missed” columns are differences in counts on the same 600-pair evaluation set.

Other number-bearing slides: slide 4's dataset map traces to Cells 05, 09, 26, 28, and 53. Slide 11 shows the selected errors from Cell 19 and the position range from Cell 15: end 258/336 (76.8%), middle 249/332 (75.0%), start 251/332 (75.6%). Its visible text does not show the `147/374` table count. The rehearsal script's Q&A notes for slide 11 give 147/374 injections caught and 14/83 clean contexts flagged, sourced from Cell 15. Slide 12 repeats the original logistic BIPIA headline from Cell 15: 758/1,000 injections caught and 103/177 clean contexts flagged.

## Source check and distinctions to keep straight

The proposal describes the planned baseline comparison. The notebook and final report contain the later BIPIA-trained, held-out-table, windowed, full Inj-SQuAD, and local-calibration experiments as well. The current deck and rehearsal script use those later results.

| Claim that can look inconsistent | What each source says | Which source supports the distinction |
|---|---|---|
| `74/374` versus `147/374` table injections caught | Slide 8 and notebook Cell 37 show 74/374 for the email/code-trained pointwise model. The rehearsal script's slide 11 Q&A notes, final report, and notebook Cell 15 show 147/374 for the original deepset logistic baseline. The current slide 11 itself shows selected errors and position recall, without the 147/374 count. | Cell 37 vs Cell 15. Same fixed table test subset, different training and calibration conditions. Both figures are supported; the second is in the report and speaker notes, not printed on the current slide. |
| `54/374` table catches | Cell 37, slide 8, and the report show this for the matched-pair model trained on email/code. It has 4/83 clean contexts flagged. | Cell 37. It uses the same held-out table test, but a different training objective from the 74/374 row. |
| `813/900` versus `510/1,000` for BIPIA pointwise | `510/1,000` is the pointwise model's result on the BIPIA test sample. `813/900` is the same fitted BIPIA model's result on the separate Inj-SQuAD test. | Cell 32 vs Cell 56. The test domain and denominator change; the score cutoff remains BIPIA-frozen. |
| `64.8%` versus `58.2%` baseline BIPIA FPR | Cell 15's generic `false-positive rate` is row-weighted: 648/1,000 repeated clean pair rows. Its `unique clean FPR`, used by the report and deck, is 103/177 contexts = 58.2%. | Cell 15 returns both statistics. The 103/177 figure is the project's headline context-level FPR. Do not compare it to 648/1,000 without naming the denominator. |
| `88.5` false alarms avoided | Cell 64 and report Table IV show a median across 100 local calibration draws on one fixed evaluation set. It is the midpoint median of draw-level count changes and can be fractional. | Cell 64. It is a median change, not an actual single-draw count. |

The result numbers in slides 5-12 match the saved notebook outputs under their stated conditions. I found no conflicting version of the 74, 147, 54, 813, or 88.5 figures in the current report/deck/script. The important qualification is the denominator or model/test condition attached to each number.

## Glossary

| Term | Meaning in this project |
|---|---|
| Indirect prompt injection | An attacker instruction placed in external text an AI application may retrieve or process. |
| Clean context | The original external document with no injected attack instruction. |
| Injected context | A copy of that document with an attack instruction inserted. |
| Matched pair | A clean document and its injected copy, kept together so their scores can be compared. |
| Feature | A numeric input to a classifier. Here, a TF-IDF word weight or one coordinate of a MiniLM embedding. |
| Tokenization | Splitting text into model-specific tokens. MiniLM's tokenizer also returns character offsets used to find attack spans. |
| TF-IDF | Term frequency times inverse document frequency. It weights words by their document occurrence and their rarity in the fitted corpus. |
| Unigram | A one-word feature. This notebook does not encode word order in its baseline TF-IDF vectors. |
| Sparse matrix | A matrix that stores nonzero word weights without storing the many zero entries. The TF-IDF vectors are sparse. |
| Logistic regression | A linear classifier that learns weights for features and returns a decision score; its fitted weights are selected by the labels. |
| LinearSVC | Scikit-learn's linear support-vector classifier. Its score is a margin from the separating boundary, not a calibrated probability. |
| `C` | Inverse regularization strength in these scikit-learn classifiers. Smaller `C` penalizes large weights more; larger `C` relaxes that penalty. |
| Fit | Learn model parameters from labeled training examples. Fitting a vectorizer learns its vocabulary and IDF weights. |
| Transform | Apply an already fitted vectorizer/encoder to text without relearning its parameters. |
| Pipeline | A chain of steps, here TF-IDF followed by a classifier. Keeping the vectorizer in the CV pipeline fits it separately inside each fold. |
| Cross-validation | Repeatedly fit on folds of training data and score on the held-out fold. Five-fold CV uses five such splits. |
| Stratified split | A split that preserves approximate label/task proportions across partitions. |
| Out-of-fold (OOF) score | A training example's score from a model that did not fit on that example's fold. |
| Decision score | Signed model output compared with a threshold. Larger scores favor the positive injection class. |
| Threshold/cutoff | The score boundary for a positive prediction; the notebook uses `score >= threshold`. |
| Calibration | Choosing a cutoff on a separate set of labeled clean examples to target a chosen FPR. It does not retrain the model. |
| Average precision (AP) | A summary of precision across recall levels using continuous scores, independent of the final cutoff. |
| Confusion matrix | Counts of true positives, false positives, true negatives, and false negatives after thresholding. |
| Precision | Fraction of predicted positive rows that are truly injected. |
| Recall | Fraction of injected test documents that are flagged. |
| F1 | Harmonic mean of precision and recall. |
| False-positive rate (FPR) | Fraction of clean examples incorrectly flagged. State the denominator: BIPIA headline FPR uses distinct clean contexts. |
| Paired ranking accuracy | Fraction of pairs where injected score is above clean score, with half credit for tied scores. |
| Paired success | Fraction of pairs where injected is flagged and clean is left unflagged. |
| Fingerprint | SHA-256 hash of text after NFKC Unicode normalization, case folding, and whitespace collapse. Used to find exact normalized overlaps. |
| Embedding | A dense vector of numbers representing a text window. MiniLM produces 384-dimensional normalized vectors here. |
| Frozen encoder | A pretrained text encoder whose weights are held fixed. The logistic regression trained on its outputs is not frozen. |
| Window | A contiguous token slice of a long document. Windows overlap so text around boundaries appears in more than one window. |
| Max-window score | The largest decision score among a document's windows. It becomes the document score. |
| Tail insertion | The Inj-SQuAD condition used here, where the capitalized attack string is appended to the end of the clean passage. |
| Domain shift | A change in content type or text source between training/calibration and testing, such as deepset to BIPIA or BIPIA to Inj-SQuAD. |

## Professor questions and short answers

### What did you ask, and what did you measure?

I asked how well small text classifiers trained on direct injection examples flag indirect attacks in external content, and how often they flag clean text. I measured document classification on fixed benchmark samples with recall and clean false-positive rates. I did not test whether an assistant follows an attack.

### Why did the project use deepset, BIPIA, and Inj-SQuAD?

deepset supplies the initial training data and an in-source holdout. BIPIA supplies the matched external email, table, and code examples, plus separate training and clean calibration partitions for target-domain experiments. Inj-SQuAD supplies a second test domain. The full 900-pair comparison uses frozen BIPIA thresholds; a separate experiment recalibrates on 50-of-300 clean passages and tests on 600 pairs.

### Why keep clean and injected versions matched?

The underlying context stays the same while the inserted instruction changes. That lets me compare their scores and measure whether the detector catches the injection without flagging its clean counterpart. The paired-success metric requires both decisions to be correct.

### Why are there 1,000 BIPIA pairs but only 177 clean contexts?

One clean context can be reused with several attack templates, categories, or insertion positions. Pair-level recall counts all 1,000 injected variants. The clean-context FPR deduplicates to 177 unique sources.

### Why do 525 eligible training contexts become 318 represented contexts?

The 525 contexts are the eligible training pool. The notebook samples 1,000 context/attack/position pairs from 115,350 candidates. A sampled pair can reuse a context, and no rule requires every training context to appear. The selected variants cover 318 contexts: 26 email, 255 table, 37 code.

### What does the 5% cap guarantee?

It guarantees that the chosen cutoff flags at most 5% of the clean calibration examples used to select it, with ties kept together. It does not guarantee a 5% FPR on a separate test set. For example, pointwise BIPIA calibration flags 8/176 (4.55%), while the test flags 17/177 (9.60%).

### Why put TF-IDF inside the cross-validation pipeline?

The vocabulary and IDF weights are learned from training text. If they were fitted before the fold split, held-out fold text would influence the feature representation. The pipeline refits TF-IDF inside each fold. The selected `C` is then reused to generate OOF scores; because CV chose `C` using all training folds, those calibration scores are not a fully nested estimate.

### What is the difference between a score, a threshold, and a prediction?

A fitted model produces a continuous score. A threshold turns it into a binary prediction using `score >= threshold`. The score orders examples; the threshold chooses the operating point. Moving a threshold can change recall and FPR without changing AP or pair ranking.

### How can paired ranking be 99.9% while recall is only 51%?

Almost every injected document can score above its paired clean document, yet both scores may fall below the cutoff. That pair ranks correctly but the injected copy is missed. Or both may exceed the cutoff, which catches the injection but also flags clean text. Ranking and threshold success differ.

### What does matched-pair training learn?

It subtracts the clean TF-IDF vector from the injected vector, labels that change positive, then adds the negated change as a negative row. The no-intercept logistic model learns which directions in feature space correspond to inserted attacks. In this experiment it did not outperform pointwise training on the fixed test sample.

### What do the 74/374 and 147/374 results mean?

They use the same table test subset and different trained models. The email/code-trained pointwise model catches 74. The original deepset logistic baseline catches 147. The matched email/code model catches 54. The table data are absent from the email/code models' fitting and calibration sets.

### Why use the maximum window score?

The attack may occupy only part of a long document. The maximum lets one high-scoring window flag the whole document. A cost is that documents with more windows get more chances to produce a high score. This project uses that rule but does not compare alternative aggregation rules.

### What does 88.5 fewer false alarms mean?

Across 100 calibration samples of 50 clean passages, the median reduction on the same 600-pair evaluation set was 88.5 false positives for MiniLM. It is the median of integer count differences, so it can end in .5. It is not a single draw with half a document.

### What would you change in a follow-up?

I would test a larger independent evaluation sample and tune thresholds on representative deployment-like clean data. Other controlled follow-ups could compare n-grams with unigrams, alternative window aggregation, or a per-task detector. Each would need its own held-out test so the changed choice is not judged on the data used to choose it.

### What evidence would show that a live assistant follows the injection?

This notebook provides none. A separate experiment would need to pass clean and injected content through a specified assistant or agent, define a behavioral outcome such as whether it follows the attack, control the task and safeguards, and evaluate those outcomes. Text classification alone cannot answer that question.

## Completion checks

- Notebook positions 1 through 64 are listed in the cell index and described in notebook order. Each entry names its heading and first-line locator; code entries use cell-local line ranges.
- Saved notebook tables support the guide's core counts: deepset 44/60; BIPIA logistic 758/1,000 and 103/177; recalibration 149/1,000 and 12/177; BIPIA pointwise 510/1,000 and 17/177; matched pair 317/1,000 and 24/177; held-out table 74/374, 54/374, and deepset baseline 147/374; Inj-SQuAD 813/900, 514/900, 332/900; local median reductions 229 and 88.5.
- Current slide values and the rehearsal script were checked against the notebook outputs and final report. The denominator distinction in Cell 15 is explained above.
- To recover the injected-side score for the Cell 19 example, the pinned baseline cells were rerun in memory. The clean score reproduces the saved `4.143` output; the project notebook was left untouched. The full notebook and MiniLM experiment were not rerun.
- The setup cell records the last saved full run date as 2026-12-02. The baseline replay used the notebook's pinned data revisions rather than current benchmark revisions.
