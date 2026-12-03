# Current Status

Snapshot of where the project stands. Update this as work progresses — it should always
reflect the current state, not a history (see `decisions.md` for the log of past decisions).

_Last updated: 2026-12-03_

## Summary

Stylometric classifier project: does "prophetic register" in biblical Hebrew/English text
reflect a detectable linguistic style (verb mood, address form, formulaic markers) rather
than just content, and does that style transfer to non-biblical prophetic/oracular
literature (Sibylline Oracles, 1 Enoch, Zoroastrian eschatology)? Repo scope, label scheme,
and data-sourcing plan are written up; source data for both the biblical corpus and all
three v1 transfer corpora is fetched; the hand-labeled seed set (510 verses after the
2026-07-22 growth pass: 184 prophetic / 180 narrative / 146 law-wisdom, including
within-scene splits for seven angel-of-the-LORD theophanies and Sinai) is built; feature
extraction (general stylometric + prophetic-specific, plus Guiraud's R) is run on it; and
the classifier has been evaluated across four feature sets (full 129-column, narrow
24-column, nostruct 18-column, normttr = nostruct with length-normalized Guiraud's R
replacing raw ttr), each under both mechanical chunking and hand-picked transfer pericopes.
One-page v1 answer: `docs/results-v1.md`. Current headline results (510-row models): seed-set CV is macro-F1 0.53-0.62 under
passage-grouped folds (2026-12-03; the earlier 0.62-0.69 came from verse-level folds that
leaked neighbouring verses across the split, and normttr is now best outright); the fw_her/fw_she artifact is gone from the full model's top coefficients;
1 Enoch's opening theophany pericope (ch. 1 vv. 1-8) scores 70-90% prophetic across all
four feature sets — the project's most robust transfer evidence; Sibylline Oracles under
normttr is now plurality-prophetic (0.373) under mechanical chunking — a first; Bahman
Yasht trends the other way (7-22% prophetic, worse each pass) and increasingly reads as a
genuine "doesn't transfer" case. Note: 1 Enoch 1:9 (the verse Jude 1:14-15 quotes) is
excluded from all analysis per the project owner's direction — the theophany result above
does not depend on it (excluding it *raised* the score). The theophany result also
survives retraining without Micah 1:3-4 / Nahum 1:2-8, seed verses that echo 1 Enoch
1:3-6 (normttr 9/10 → 8/10, still Bonferroni-significant). See `docs/classifier.md`'s
"Passage-grouped cross-validation", "1 Enoch 1:3-6 parallels" and "1 Enoch 1:9 excluded"
sections for the full current numbers.

## In progress

- Nothing actively in flight. Candidate from the structural-features pass: an
  Early-Modern-English-aware parse, or MACULA Hebrew-side features (the v2 plan), to
  separate poetic inversion from noise. The modern parser can't, which inflates the struct
  model's noise floor. Candidate next steps, per `docs/classifier.md`: hand-picking
  more transfer pericopes (the pericope evaluation is still 160 chunks / 12 pericopes,
  unchanged by the seed-set growth), especially prose-translated comparison material to
  test whether the prose/verse-form split holds beyond one corpus each; and digging into
  the two loose ends the growth pass surfaced — why the Revelation 18 / Sibylline
  "Woe on Babylon" mirror pairing didn't help that pericope the way the Isaiah 5 /
  1 Enoch 94 woe pairing appears to have, and whether Bahman Yasht's steady decline is
  the honest "doesn't transfer" answer for Pahlavi summary-prose.

## Done

- Fixed learner + v1 summary (2026-12-03): every feature set now saves logistic
  regression (`--learner`, default LR). narrow, normttr, struct and structonly were
  already LR and are unchanged. nostruct (was SVM) has floor 0.301, and ch1_theophany is 10/10.
  full (was SVM) under LR calls 57% of uniform word salad prophetic (floor 0.567), so it's
  retired for transfer claims. Net result is the same as before: ch1_theophany survives
  Bonferroni under narrow/nostruct/normttr, including without the Micah/Nahum parallels.
  Sibylline Oracles is above the floor under nostruct and normttr. Bahman Yasht doesn't
  transfer. Wrote `docs/results-v1.md`, the one-page v1 answer.
- Passage-grouped CV + Enoch-parallel check (2026-12-03): `src/train_classifier.py` now
  uses `StratifiedGroupKFold` grouped by book + chapter (68 passages); `--cv verse`
  reproduces the old numbers exactly. Macro-F1 under grouped CV: full 0.556 (was 0.692),
  narrow 0.614 (0.676), nostruct 0.578 (0.621), normttr 0.619 (0.663), struct 0.605
  (0.666), structonly 0.527 (0.565). (Best-learner scores; see the entry above for LR.) The full model was partly memorising passages.
  LR vs. SVM is a noise-level pick, so narrow (LR→SVM) and nostruct (SVM→LR) changed
  learner. Their pericope and null-control numbers moved for that reason; the other
  four models are unchanged. Re-ran `eval_pericopes.py` and `null_control.py --rescore`
  (new flag: rescores the same null chunks). ch1_theophany still survives Bonferroni
  under narrow/nostruct/normttr. New `src/enoch_parallels_check.py` refits each model
  without Micah 1:3-4 and Nahum 1:2-8 (same learner): normttr 9/10 → 8/10 (p=0.0011,
  still survives Bonferroni), narrow and nostruct hold, and full drops 7/10 → 5/10 (no
  longer nominal). No pericope changes Bonferroni status. Writeup in `docs/classifier.md`;
  entry in `decisions.md`.
- Structural features (2026-11-23): `src/structural_features.py` adds 27 order-sensitive
  features: 20 POS bigrams chosen from the seed set; clause-initial verb, conjunction and
  subject rates from the dependency parse; verb-subject inversion; first-verb position;
  dependency distance; and clause density. Archaic verbs are modernized for parsing
  only (saith→says, -eth→-s), and the features are written as sidecar CSVs. New models:
  `--features struct` (normttr + structural) and `--features structonly`. Results:
  structure alone reaches macro-F1 0.565 (chance ≈0.33), with linguistically sensible
  coefficients ("And"-initial→narrative, AUX→VERB and VS inversion→prophetic). It adds
  nothing to normttr on CV (0.663 vs 0.666). Pair agreement under shuffling falls to
  0.45-0.55 (the old models are 0.79-0.85), so the new features respond to order. The
  catch: the combined struct model calls 50% of shuffled text prophetic, because the
  modern parser reads disorder like poetic inversion. No transfer corpus clears either
  structural floor. The 1 Enoch theophany is the only pericope above the structonly
  floor (7/10, p=.028, nominal only). The null control gained a matched `verse_flat`
  condition, which corrected its Finding 1. Writeup in `docs/structural-features.md`.
- Null-control baseline (2026-11-23): `src/null_control.py` scores 1000 chunks in each of
  four null conditions (uniform KJV word salad, frequency-weighted KJV word salad,
  word-order-shuffled KJV verses, untouched KJV verses outside the seed set) with all four
  saved models. The idea comes from TempleOS's random-word/random-passage oracle as a
  machine test for apophenia. Results: the noise floor is 0.23-0.37 prophetic depending on
  the model, not 0. Shuffled verses score the same as real verses, so at chunk level the
  models read lexical profile, not syntax. Under mechanical chunking, 1 Enoch is at the
  noise floor, Bahman Yasht is below it, and only Sibylline Oracles clears it (+5.6 to
  +7.1pp, z of about 6-7, under nostruct/normttr). The 1 Enoch ch1_theophany pericope
  (vv. 1-8) beats the floor with Bonferroni correction under narrow/nostruct/normttr, so
  the headline result survives. Writeup in `docs/null-control.md`.
- 1 Enoch 1:9 exclusion (2026-07-22): per the project owner's direction, 1 Enoch 1:9 (the
  verse Jude 1:14-15 quotes) is excluded from all analysis — stripped from mechanical
  chunking in `src/chunk_transfer_corpora.py` (with a one-match assertion) and cut from the
  `ch1_theophany` pericope boundary in `src/transfer_pericopes.py` (now vv. 1-8). Jude
  1:14-15 stays in the seed set on its own canonical authority. Re-ran everything: transfer
  numbers moved ≤0.001 under mechanical chunking, and the vv. 1-8 pericope scores *higher*
  without the quoted verse (70/90/80/90% prophetic across full/narrow/nostruct/normttr vs.
  64/82/73/82 before) — the transfer finding never depended on 1 Enoch 1:9, and its removal
  also eliminates any concern the score was inflated by near-identical text to a seed-set
  verse. Entry in `decisions.md`; note added to `docs/study-notes/enoch.md`.
- Seed-set growth pass (2026-07-22): grew `src/build_seed_set.py`'s reference list from 345
  to 510 verses (184/180/146), targeting `docs/seed-set.md`'s own known-gaps list — new
  prophetic *variety* (woe oracles incl. Isaiah 5:8-15 chosen to match 1 Enoch 94's
  woe-series form, comfort oracle, first-person divine retrospective, third-person theophany
  poetry, Revelation 18:4-8 chosen both to mirror the Sibylline "Woe on Babylon" pericope
  and to break the fw_her/fw_she-implies-narrative correlation with her/she-dense prophetic
  text), new narrative styles (first-person memoir, NT narrative), and the
  Deuteronomy/Numbers/Ecclesiastes law-wisdom gap (incl. the Shema as a deliberate
  boundary case). Retrained all four feature sets and re-ran both evaluations. CV held
  (0.69/0.68/0.63/0.67 accuracy), fw_her/fw_she dropped out of the top coefficients, the
  Jude-anchor pericope strengthened (64-82% across all four sets), Sibylline Oracles went
  plurality-prophetic under normttr, Bahman Yasht declined further, and the Rev-18 mirror
  didn't move "Woe on Babylon" (33%) — full numbers in `docs/classifier.md`'s "Grown seed
  set" section, growth rationale in `docs/seed-set.md`.

- 1 Enoch framing clarification (2026-07-22): per the project owner's direction, corrected
  `docs/study-notes/enoch.md` and the README to state explicitly that 1 Enoch is a
  linguistic comparison text, not a source of truth — the canonical "prophesied" label in
  Jude 1:14-15 belongs to Jude's own verses, not to the book of 1 Enoch (non-canonical in
  the Protestant canon; Jude quoting it follows the Acts 17:28 / Titus 1:12
  inspired-author-quotes-uninspired-text pattern). Transfer corpora are non-canonical *by
  design* — that's what makes them a transfer test — and their classification measures
  style, never truth or scriptural status. Supersedes the earlier "the canon's own label"
  phrasing; see the 2026-07-22 entry in `decisions.md`.
- Length-normalized ttr / normttr feature set (2026-07-22): added `ttr_guiraud` (Guiraud's R,
  unique words / sqrt(n)) to `src/extract_features.py` and a fourth feature set,
  `--features normttr` (nostruct with raw `ttr` swapped for `ttr_guiraud`), to
  `src/train_classifier.py`. Raw ttr is a known sample-size artifact (shorter chunks show
  higher ttr regardless of genre), and Sibylline Oracles's chunks average 18.1 words vs.
  1 Enoch's 25.3 — a plausible confound on top of the verse-form one nostruct surfaced.
  Result: partial fix. Guiraud's R pulls Sibylline Oracles's mean back inside the seed set's
  range (3.66, vs. raw ttr's 0.914 sitting above the seed set's max of 0.857); seed-set CV
  accuracy improved (0.66 vs. nostruct's 0.63); Sibylline Oracles's law-wisdom share under
  mechanical chunking dropped from 53.1% to 42.9% (no longer a majority verdict). But the
  freed-up mass went mostly to "narrative" (19.2% → 23.9% prophetic, barely moved) — so this
  fixes the false law-wisdom-majority result without manufacturing a prophetic signal that
  wasn't otherwise there. `normttr` is now the recommended feature set going forward (best
  CV accuracy among the reduced sets, most defensible coefficients, no known unfixed
  confound). Full writeup in `docs/classifier.md`.

- Length-confound test / nostruct feature set (2026-07-22): added `--features nostruct` to
  `src/train_classifier.py` (18 columns: narrow minus `avg_sent_len`/`std_sent_len`/
  `avg_word_len`/`n_words`, isolating whether sentence-length statistics specifically were
  behind the narrow model's Sibylline-Oracles-as-law-wisdom result) and extended
  `src/eval_pericopes.py` to apply all three saved models. Result: the confound did **not**
  go away (Sibylline Oracles still 53.1% law-wisdom under mechanical chunking, near-identical
  to narrow's 52.7%) — ruling out sentence length as the specific mechanism. Traced the real
  cause instead: Sibylline Oracles's `ttr` (0.914) sits above the entire seed set's range
  (max 0.857, law-wisdom), and its POS profile (verb/subordinating-conjunction density) sits
  closer to law-wisdom than prophetic — an artifact of Terry's 1890 English hexameter
  translation (short lines, high per-chunk lexical variety), not legal content. Bahman Yasht
  (also verse-translated) shows the same elevation (ttr 0.880) and the same even split;
  1 Enoch (prose-translated, Charles 1913) doesn't (ttr 0.792) and is the corpus whose
  transfer result has held up. New, better-supported reading: the confound is
  translation-*form* (verse vs. prose), not length or vocabulary era, and it isn't fixable
  by dropping more feature columns since `ttr`/POS carry the same signal `n_words` did.
  Full writeup in `docs/classifier.md`.
- Hand-picked transfer pericopes (2026-07-21): `src/transfer_pericopes.py` hand-selects 12
  coherent passages across the three transfer corpora (the seed-set editorial method,
  applied to the transfer corpora — e.g. 1 Enoch's opening theophany that Jude 1:14-15
  quotes, its "Woes for the Sinners" chapter, the Watchers' descent narrative; Sibylline
  Oracles' "Prophecy of Christ" and "Woe on Babylon"; Bahman Yasht's opening
  dream-narrative vs. Ahura Mazda's prophetic answer, and its closing resurrection oracle),
  targeting the chunking-mismatch confound named in the narrowed-feature entry below.
  First attempt applying the models to whole-pericope features (110-767 words) surfaced a
  *second* confound before it could mislead anyone: `n_words` (max 59 in the seed set) blew
  so far past the training range that every single pericope predicted "narrative"
  regardless of content. Fixed by sentence-chunking within each hand-picked pericope (160
  chunks), keeping the units length-comparable to training data while still only ever
  drawn from a deliberately chosen coherent passage. Result (`src/eval_pericopes.py`):
  under the full feature set, all three corpora scored 43-51% prophetic (up from 27-39% on
  mechanical chunking), and the Jude-quoted 1 Enoch passage specifically scored 64%
  (full model) / 82% (narrow model) prophetic — the single cleanest result in the project.
  But the narrow model doesn't replicate the broader improvement (Sibylline Oracles drops
  back to 24.3%), repeating the law-wisdom-as-default pattern from the narrowed-feature
  mechanical-chunking pass. Full numbers and interpretation in `docs/classifier.md`.
- Narrowed-feature classifier (2026-07-21): re-ran `src/train_classifier.py --features
  narrow` (24 columns: prophetic-specific features + non-lexical general-stylometric
  features, dropping the 92 `fw_*` function-word columns implicated in the earlier
  `fw_her`/`fw_she` overfitting finding). Seed-set CV accuracy barely moved (macro-F1
  0.686 → 0.691) but feature importance got much more defensible —
  `divine_speech_formula` became the single strongest prophetic-class feature. However the
  transfer result got *harder* to read, not easier: prophetic share dropped in all three
  corpora, and Sibylline Oracles got labeled law-wisdom over half the time (0.527) — traced
  to its translated-hexameter sentence length/word-length coincidentally matching the seed
  set's law-wisdom passages structurally, not genre. Net effect: narrowing fixed one
  confound (topic-leaking vocabulary) and exposed a second one underneath it
  (sentence-length statistics acting as a chunking-shape proxy rather than a genre marker).
  Neither the full nor the narrowed feature set has produced a transfer result trustworthy
  enough to call "transfers" or "doesn't transfer" — both readings are still live. Full
  writeup, including the specific numbers for both variants side by side, in
  `docs/classifier.md`.
- Classifier (2026-07-21): `src/chunk_transfer_corpora.py` sentence-chunks the three
  transfer corpora and extracts the same feature set as the seed set (4274 chunks total).
  `src/train_classifier.py` trains logistic regression vs. linear SVM (5-fold CV, macro-F1
  0.686 vs. 0.660 — logistic regression selected), evaluates on the seed set (68% CV
  accuracy; prophetic is the hardest class, confused mostly with narrative), and applies
  the fitted model to the transfer corpora. **None of the three transfer corpora came back
  majority-prophetic** (1 Enoch 39.0% prophetic, Bahman Yasht 27.2%, Sibylline Oracles
  35.8%) despite all three being sourced as heavily/near-purely oracular content — a
  real, so-far-unresolved result, not yet a clean "prophetic register does/doesn't
  transfer" answer. Also found a concrete overfitting risk in the trained model's own
  feature-importance ranking: top coefficients include `fw_her`/`fw_she`, which turn out to
  almost entirely track which narrative passages happen to be about women (Ruth, Hagar) —
  vocabulary tied to which books were picked, not narrative register generally. Full
  methodology, results, and the three candidate explanations for the weak transfer result
  (translator-era vocabulary vs. genre, chunking-method mismatch between curated seed
  verses and mechanically-chunked transfer prose, small/high-dimensional training set) are
  in `docs/classifier.md`.
- Sinai seed-set additions (2026-07-21): added the Sinai theophany (Exodus 19-20) to
  `data/seed_set.csv`, split not narrative/prophetic like the angel-of-the-LORD scenes but
  prophetic/law-wisdom — Exodus 20:1-2 (divine self-declaration) is prophetic, 20:3-17 (the
  commandments) is law-wisdom, Exodus 19:16-20 (thunder/cloud/trumpet scene-setting) is
  narrative. Also added Micah 1:3-4 (prophetic, reuses Sinai storm-theophany imagery as
  judgment poetry). This is the seed set's clearest illustration of where the
  prophetic/law-wisdom feature overlap (see feature-extraction entry below) comes from: the
  Decalogue's commandments turned out to have the single highest second-person density of
  any passage in the set. Full writeup in `docs/study-notes/sinai.md`. Seed set is now 345
  verses (127 prophetic, 130 narrative, 88 law-wisdom).
- Angel-of-the-LORD seed-set additions (2026-07-21): added seven theophany scenes
  (Genesis 16 & 22, Exodus 3, Judges 6 & 13) to `data/seed_set.csv`, each split at the
  seam between the angel's narrative appearance (narrative class) and the angel's
  first-person divine speech (prophetic class) — a direct, within-scene test of the
  README's "oracle-bearing verses excluded even within narrative books" rule. Rationale,
  per-episode table, and feature-extraction validation (the "speaks" half consistently
  scores higher on second-person/future-modal density than the "appears" half of the same
  scene) are in `docs/study-notes/angel-of-the-lord.md`. Also corrected an earlier call: Genesis 22
  ("saith the LORD" verses 16-18) was originally excluded as too hard to excise cleanly —
  turned out not to be true once specifically re-examined. Seed set is now 321 verses (123
  prophetic, 125 narrative, 73 law-wisdom).
- Feature extraction (2026-07-21): `src/extract_features.py` writes
  `results/seed_set_features.csv` (136 columns: function-word frequencies, sentence/word
  stats, TTR, POS-tag proportions, plus prophetic-specific divine-speech-formula,
  second-person, vocative, future-modal, and imperative density). Function-word list and
  general-stylometric feature shape borrowed from `../kjv-stylometry-repo` for
  cross-project comparability. Full writeup, caveats (spaCy mis-tags archaic KJV forms;
  `Mood=Imp` never fires so imperative density uses a bare-infinitive-first-word heuristic
  instead), and class-mean findings (divine-speech-formula/vocative are prophetic-exclusive
  but near-tautological; second-person/imperative density don't cleanly separate prophetic
  from law-wisdom, since legal commands use as much direct address as oracle does) are in
  `docs/features.md`.
- Seed set exploration notebook (2026-07-21): `notebooks/01_seed_set_exploration.ipynb`,
  executed. Label balance, verse-length distribution by class, sample verses, and a
  word-overlap/Jaccard check on the Jude 1:14-15 / 1 Enoch 1:9 pair (0.46 similarity,
  confirming the near-verbatim quotation from `docs/study-notes/enoch.md`).

- Seed set (2026-07-21): `src/build_seed_set.py` pulls a hand-curated reference list of
  verse ranges out of `data/Bible-kjv/` into `data/seed_set.csv` (293 verses: 107
  prophetic, 113 narrative, 73 law-wisdom). Reference list and selection rationale — what
  counts as "oracle-bearing" vs. clean narrative, why certain passages were excluded — is
  in `docs/seed-set.md`. Includes Genesis 5:21-24 (Enoch) in the narrative class and Jude
  1:14-15 in the prophetic class.
- Enoch deep dive (2026-07-21): `docs/study-notes/enoch.md` collects every canonical mention
  of Enoch (Genesis 4 vs. 5 — two different people; Luke 3; Hebrews 11; Jude 1) and traces
  the textual link this project turned up: Jude 1:14-15 is a near-verbatim quotation of
  1 Enoch 1:9, and Jude explicitly calls it "prophesied." That's a same-register anchor
  point pairing a seed-set verse with the 1 Enoch transfer corpus where the prophetic
  label isn't this project's editorial call — it's the canon's own. Both verses are now in
  `data/seed_set.csv`.
- Data pipeline (2026-07-20): `src/setup_data.py` clones `aruljohn/Bible-kjv` into
  `data/Bible-kjv/` (gitignored, same convention as `kjv-stylometry-repo`) and scrapes the
  three ready transfer corpora from sacred-texts.com into `data/transfer/*.txt` (vendored,
  committed — small public-domain texts per the README's repo-layout note). Script is
  rerunnable (`--kjv-only` / `--transfer-only` / `--corpus <name>`) and paces requests
  2s apart to stay under sacred-texts.com's Cloudflare rate limit.
  - `data/transfer/sibylline_oracles.txt` — Terry 1890 translation, Books I–XIV.
  - `data/transfer/1_enoch.txt` — Charles 1913 translation, Chapters I–CVIII.
  - `data/transfer/bahman_yasht.txt` — West 1897 translation (SBE vol. 5), Observations +
    Chapters I–III. Page range for this one required manual correction after the first
    scrape pulled the adjacent "Selections of Zâd-sparam" text instead — sacred-texts.com's
    per-work index pages don't reliably map to contiguous page-number ranges within a
    compilation volume.
- Scoping/docs: README (research question, label scheme, feature plan, repo layout),
  `docs/data-sources.md` (full sourcing research and per-corpus license status).

## Open questions / blockers

- None blocking. Known caveat: Bahman Yasht (4 pages, 3 chapters) is much shorter than the
  other two transfer corpora — worth watching for whether it gives the classifier enough
  signal to evaluate transfer meaningfully on its own.

## Next up

- v1 is written up in `docs/results-v1.md`. Next work is v2: more hand-picked pericopes
  (especially prose-translated comparison material), Hebrew-side features (MACULA) or an
  Early-Modern-English-aware parser for the structural set, and book-level held-out CV.
