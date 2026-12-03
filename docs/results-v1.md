# Results, v1

_As of 2026-12-03. This is the one-page answer. The dated logs in
[classifier.md](classifier.md), [null-control.md](null-control.md) and
[structural-features.md](structural-features.md) explain how each number was reached and
what was tried along the way._

## Question

Is "prophetic register" in the English Bible (KJV) a detectable linguistic style, made
of things like verb mood, forms of address and formulaic markers, rather than just
content? And does a classifier trained on that style recognise it in non-biblical
oracular literature: 1 Enoch (Charles 1913), the Sibylline Oracles (Terry 1890) and the
Bahman Yasht (West 1897)?

The transfer corpora are comparison texts. A "prophetic" label measures style only. It
says nothing about truth or scriptural status (see [study-notes/enoch.md](study-notes/enoch.md)).

## Short answer

1. **Inside the canon, yes, modestly.** A 20-feature model separates prophetic, narrative
   and law-wisdom verses at macro-F1 0.62 (chance ≈0.33), even when whole passages are
   held out. Word order alone (no vocabulary) gets 0.53.
2. **Transfer: one robust case, one marginal, one negative.** The opening theophany of
   1 Enoch (1:1-8) reads as prophetic far above the noise floor under every recommended
   model, including after removing the seed verses that echo it. Sibylline Oracles is
   slightly above the floor under mechanical chunking. Bahman Yasht doesn't transfer.
   Most other transfer passages sit at the floor.

## Setup

- **Seed set:** 510 hand-labelled KJV verses (184 prophetic / 180 narrative / 146
  law-wisdom) from 68 passages, including within-scene splits where an angel of the LORD
  appears (narrative) and then speaks (prophetic). [seed-set.md](seed-set.md)
- **Features:** the recommended set, **normttr**, has 20 columns: divine-speech formula,
  second-person, vocative, future-modal and imperative density, POS proportions, and
  Guiraud's R for lexical diversity. Two related reduced sets, narrow and nostruct, are
  reported alongside it as checks. [features.md](features.md)
- **Model:** standardised logistic regression for every feature set. Linear SVM is also
  cross-validated for reference, but it scores within noise of LR, and choosing between
  them by CV made the saved model unstable.
- **Validation:** 5-fold CV grouped by passage (book + chapter), so neighbouring verses
  never sit on both sides of a split. Verse-level folds overstated macro-F1 by
  0.04-0.14.
- **Noise floor:** every transfer number is compared with the share of KJV word salad and
  word-shuffled KJV verses that the same model calls prophetic, not with 0%. The floor is
  0.30-0.37 for the recommended models. [null-control.md](null-control.md)

## Within the canon

| feature set | columns | macro-F1, passage-grouped CV |
|---|---|---|
| **normttr** (recommended) | 20 | **0.619** |
| struct (normttr + word order) | 47 | 0.605 |
| narrow | 24 | 0.596 |
| nostruct | 20 | 0.578 |
| full (incl. 92 function words) | 129 | 0.552 |
| structonly (word order only) | 27 | 0.527 |

Prophetic is the hardest class (recall 0.48): 55 of its 184 verses are called narrative
and 40 law-wisdom. The strongest prophetic features are divine-speech formulae ("thus
saith the LORD", +0.83) and future modals (+0.41). Second-person address, which you might
expect to mark oracle, actually points to law-wisdom (+0.40) and slightly away from
prophetic (−0.16): the commandments use more direct address than the prophets do. The full model is retired. It memorised passages (largest CV drop), its
coefficients picked up who a passage was about (`fw_her`/`fw_she`), and its LR fit calls
57% of random word salad prophetic.

## Transfer: mechanical chunking

Each corpus is split into sentence-sized chunks. The numbers are the share called
prophetic, minus the model's noise floor (z is one-sample against the floor).

| corpus | chunks | normttr (floor 0.302) | nostruct (floor 0.301) | narrow (floor 0.373) |
|---|---|---|---|---|
| 1 Enoch | 1395 | 0.262 (−0.040) | 0.243 (−0.058) | 0.265 (−0.108) |
| Bahman Yasht | 713 | 0.150 (−0.152) | 0.114 (−0.187) | 0.133 (−0.240) |
| Sibylline Oracles | 2165 | **0.373 (+0.071, z=7.2)** | **0.338 (+0.037, z=3.7)** | 0.322 (−0.051) |

Whole-corpus chunking mixes oracle with narrative frame, lists and commentary, so
most of it is not expected to be prophetic. Even so, only Sibylline Oracles clears the
floor, and only under two of the three models. Under nostruct its margin is about
twice the floor's own sampling error (±1.5pp).

## Transfer: hand-picked pericopes

These are 12 coherent passages chosen the same way the seed set was, sentence-chunked
within each passage. Prophetic chunks / total, one-sided exact binomial against the
floor. `**` survives Bonferroni across 12 (p < 0.0042), `*` is p < 0.05.

| corpus | pericope | normttr | nostruct | narrow |
|---|---|---|---|---|
| 1 Enoch | **ch1_theophany (1:1-8)** | **9/10 \*\*** | **10/10 \*\*** | **9/10 \*\*** |
| 1 Enoch | ch10_judgment | 11/25 | 10/25 | 11/25 |
| 1 Enoch | ch94_woes | 5/9 | 4/9 | 4/9 |
| 1 Enoch | ch14_throne_vision | 5/26 | 4/26 | 6/26 |
| 1 Enoch | ch6-7_watchers (narrative) | 3/15 | 1/15 | 3/15 |
| Sibylline | **book1_prophecy_of_christ** | 9/17 \* | **11/17 \*\*** | 8/17 |
| Sibylline | book3_woe_babylon | 2/6 | 1/6 | 2/6 |
| Sibylline | book3_oracle_against_idolatry | 2/12 | 2/12 | 2/12 |
| Sibylline | book1_creation | 2/21 | 2/21 | 2/21 |
| Bahman Yasht | final_resurrection_oracle | 4/14 | 3/14 | 4/14 |
| Bahman Yasht | ch1_ahuramazda_oracle | 1/2 | 1/2 | 1/2 |
| Bahman Yasht | ch1_zoroaster_dream (narrative) | 0/2 | 0/2 | 0/2 |

The narrative controls (the Watchers' descent, Zoroaster's dream) score low, as they
should.

### Robustness of the theophany result

- **1 Enoch 1:9 excluded.** It's the verse Jude 1:14-15 quotes, and the pericope stops at
  v. 8. Excluding it raised the score.
- **Micah 1:3-4 and Nahum 1:2-8 removed from training.** These seed verses share 1 Enoch
  1:3-6's imagery: God comes forth and treads the earth, and the mountains melt like wax.
  With the 9 verses removed and the learner held fixed, the theophany scores normttr
  **8/10 (p=0.0011 \*\*)**, nostruct 8/10 \*\* and narrow 9/10 \*\*. No pericope changes
  Bonferroni status (`results/enoch_parallels_check.txt`).
- **Word order.** The structonly model, which sees no vocabulary, also puts the theophany
  above its floor (7/10, p=0.028, nominal only). It's the only pericope that does.

## Caveats

- **Translation form is a confound.** The two verse-translated corpora (Sibylline Oracles,
  Bahman Yasht) differ from the prose seed set in lexical diversity and POS profile for
  reasons unrelated to genre. Guiraud's R reduces this, but some of it remains.
- **The modern parser can't read KJV poetic inversion.** spaCy treats it like scrambled
  word order, so the struct model calls 50% of shuffled text prophetic, and structural
  features don't transfer measurably yet.
- **Small pericopes.** The Bahman Yasht pericopes have 2-14 chunks. "Doesn't transfer" is
  well supported under mechanical chunking but thin at pericope level.
- **One translation tradition.** Everything here is in English. Whether the signal is in
  the Hebrew or comes from KJV style is a v2 question (MACULA Hebrew features).
- **Twelve pericopes.** The pericope result rests on a small, hand-chosen set. Choosing
  them before seeing scores was the safeguard; more pericopes would strengthen it.

## Reproduce

```
python src/setup_data.py                 # KJV clone + transfer corpora
python src/build_seed_set.py
python src/extract_features.py
python src/chunk_transfer_corpora.py
python src/transfer_pericopes.py
python src/structural_features.py        # sidecar struct_* features (needs the two above)
for f in all narrow nostruct normttr struct structonly; do
    python src/train_classifier.py --features $f
done
python src/eval_pericopes.py
python src/null_control.py               # or --rescore to reuse saved null chunks
python src/enoch_parallels_check.py
```

## Next (v2)

- More hand-picked pericopes, especially prose-translated comparison material.
- Hebrew-side features (MACULA) or an Early-Modern-English-aware parser, to separate
  poetic inversion from noise.
- Book-level held-out CV, to test whether register generalises to unseen books.
