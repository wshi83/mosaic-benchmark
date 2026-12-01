# Extension Pre-Registration (E0) — frozen 2026-06-12, before any paid run

All conditions, thresholds, seeds, and budgets below are fixed BEFORE execution.
Source of occurrence estimates: `docs/extension_research.json` (verified 2026-06-12);
rates marked (est.) are re-computed exactly from labels at normalization time and the
exact values recorded in `experiments/ext/occurrence_actual.json` — conditions do not
change based on what we observe, only the recorded denominator.

## Global protocol

- Seeds: trials use seeds 0..7 (8 trials, cheap text) or 0..2 (3 trials, vision/audio/video).
- Budgets: paper defaults B=128 (aggregation), 256 (retrieval), 16 (taxonomy);
  sweeps B ∈ {32, 64, 128, 256, 512, 1024} on designated sweep datasets
  (Civil Comments, COCO, Speech Commands).
- Oracles (probed and FROZEN 2026-06-12): text = gpt-5.4-nano (reasoning_effort none;
  probe: OK); vision/video frames = gpt-5.4-nano (vision probe: OK; reasoning low);
  audio = gpt-audio-mini (available on key; price verified at smoke gate before full runs).
  Gemini Flash-Lite unavailable (no GOOGLE_API_KEY) — OpenAI fallback documented.
  Oracle-sensitivity ablation re-runs a fixed 6-condition subset with Claude Haiku 4.5 and gpt-5.5.
- Per-modality reasoning effort: text none; vision low (measured in reproduction:
  41.7%→90% accuracy); audio probed at smoke and frozen there.
- Methods: uqe, uqe-batched (batch-size ablation {1,8,16,32,50}; default 16 — smoke-gate
  calibration 2026-06-12: balanced-probe accuracy per-row 88.5% / batch16 92.7% /
  batch32 88.5% with FP-flip on gpt-5.4-nano), udf, mips, lc, lotus
  (sem_filter/sem_agg/sem_topk), palimpzest (where workload maps).
- Metrics: relative error + signed bias; budget-capped F1 (recall = TP/min(B, #pos));
  EMD (1−cos of name embeddings, text-embedding-3-large@1024); bootstrap CI coverage
  @90/95 (1,000 resamples); $ cost from ledger; oracle accuracy vs GT reported per condition.
- Statistical claims pre-registered: (H1) uqe-batched ≥30% rel. error reduction vs uqe on
  vision aggregation at equal budget; (H2) stratified CI coverage within ±5pp of nominal;
  (H3) UQE Pareto-dominates udf and lc on ≥80% of tier-1 conditions.

## Per-dataset conditions

### Civil Comments (1.80M train rows; thresholds: label fraction ≥0.5 = positive, pre-registered; sensitivity ±0.1 reported)
- AGG: "the comment is toxic (rude or disrespectful)" [toxicity≥0.5, 8.0%]; "the comment insults someone" [insult≥0.5]
- RETR: "severely hateful or abusive comment" [toxicity≥0.8, 1.7%]; RARE: "contains a threat of violence" [threat≥0.5, 0.24%]
- GROUPBY: dominant toxicity subtype among toxic rows (insult/obscene/threat/identity_attack/sexual_explicit)

### Amazon Reviews 2023 (Gift_Cards 152,410 + All_Beauty 701,528)
- AGG: "the reviewer is dissatisfied with the product" [rating≤2, est. 13–15%]; "fully satisfied and would recommend" [rating=5]
- RETR: "reports the product broke, failed, or was unusable" [rating=1, est. 8–10%]; RARE: 1-star within Gift_Cards [est. 2–4%]
- GROUPBY: "what kind of product is being reviewed" over the pooled 2-category table [GT=category]
- MIXED-PREDICATE (engine-surface): COUNT WHERE "dissatisfied" AND verified_purchase=true

### GoEmotions (simplified train, 43,410)
- AGG: "expresses gratitude" [6.1%]; "expresses anger or annoyance" [anger∪annoyance ~10%]
- RETR: "the commenter is afraid or nervous" [fear∪nervousness ~1.7%]; RARE: "expresses grief or mourning" [grief 0.18%]
- GROUPBY: emotion (28-way). Multi-label semantics: positive iff label set contains the target.

### CLINC150 plus (train 15,250)
- AGG: "the query is about travel (flights, visas, vacation plans)" [travel domain 9.8%]; "about cooking, food, or restaurants"
- RETR: "wants to cancel, freeze, or stop something" [~2.0%]; RARE: out-of-scope queries [1.64%; oracle is given the 10-domain scope list — pre-registered prompt]
- GROUPBY: domain (10-way; GT via published intent→domain map)

### MASSIVE en-US (train 11,514)
- AGG: "wants to create or modify a calendar entry" [calendar_set 7.0%]; "asks about the weather" [5.0%]
- RETR: "complains about or adjusts audio volume" [audio scenario 2.5%]; RARE: "asks how to cook something" [cooking_query 0.035%]
- GROUPBY: scenario (18-way)

### COCO val2017 (5,000 images; train2017 118,287 scale run)
- AGG: "the image contains at least one person" [~45%]; "contains a dog" [~5%]; **AVG: "how many distinct objects are in the image"** [GT mean 7.3]
- RETR: "contains a traffic light" [~5%]; RARE: "contains a hair drier" [~0.3%]
- GROUPBY: supercategory of the most prominent object (12-way)

### iNaturalist 2021 val (100,000 images, full lineage GT)
- AGG: "the organism is a bird" [Aves]; "is a plant" [Plantae]; "is a fungus"
- RETR: "shows an insect on a flower" (behavioral; GT Insecta∩flower-visiting families approximated by Insecta — recorded); RARE: single rare species common-name conditions [<0.05%]
- GROUPBY: taxonomic class (13-way kingdom/class level)

### Places365 val (36,500; 100/class)
- AGG: "an outdoor scene" [~50%, devkit indoor/outdoor map]; "a place where food is prepared or served"
- RETR: "an ice skating rink" [0.27%]; RARE: any single scene = 0.27% by construction
- GROUPBY: 16 scene super-categories (devkit hierarchy)

### Speech Commands v2 (99,720 1-s clips)
- AGG: "the speaker says a number word" [~37%]; "says a movement/direction command (up/down/left/right)" [~11%]
- RETR: "the speaker says 'stop'" [3.7%]; RARE: "says 'forward' or 'backward'" [~2.6% union]
- GROUPBY: spoken word (35-way)

### UrbanSound8K (8,732 clips)
- AGG: "a dog is barking" [11.5%]; "construction/machinery noise" [drilling+jackhammer+engine ~34%]
- RETR: "an emergency siren is sounding" [10.6%]; RARE: "a gunshot is heard" [4.3%]
- GROUPBY: sound source (10-way published taxonomy)

### CREMA-D (7,442 clips; Bayes-ceiling note: human audio-only agreement ~70%)
- AGG: "the speaker sounds angry" [17.1%]; "sounds emotionally neutral" [14.6%]
- RETR: "the speaker sounds fearful" [~17%]
- GROUPBY: emotion (6-way)

### MSR-VTT (10,000 clips; HF copy is video-only, no audio — recorded)
- AGG: "a music video or music performance" [~15%]; "about food or cooking" [~8–10%]
- RETR: "shows cooking" [~4–5%]; RARE: "is an advertisement" [~1–2%]
- GROUPBY: category (20-way)

### Kinetics-400 val (19,906 rows / ~19,881 usable clips)
- AGG: "people are dancing" [~2.5% union of dance classes]; "involves a musical instrument" [~5%]
- RETR: RARE: "someone is playing guitar" [~0.25%] — extreme rare-event flagship
- GROUPBY: coarse parent action groups [~38; mapping transcribed from arXiv:1705.06950 appendix — recorded in repo]

## Exclusions & notes (pre-registered)
- CelebA: tier-2/ablation only (face-data ethics; research-only license) — not in headline tables.
- DocETL police corpus: not obtainable — excluded.
- TAG-Bench aggregation GT: derived by executing the queries' SQL on BIRD DBs; derivation scripts in repo.
- Healthcare subset of UDA-Bench: GT is sampled-only — excluded from per-row metrics; other 5 subsets used.
