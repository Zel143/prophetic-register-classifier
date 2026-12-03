# Prophetic Register Classifier

A stylometric study of "prophetic register" in biblical Hebrew/English text,
and whether that register transfers to prophetic/oracular literature outside
the biblical canon.

## Research question

Prophetic writing (oracles, judgment speech, apocalyptic vision) reads
differently from narrative, law, or wisdom text — but is that difference a
matter of *content* (what's being said) or *register* (a detectable
linguistic style: verb mood, address form, formulaic markers, structure)?

This project trains a classical ML classifier (logistic regression / SVM) on
hand-labeled biblical text to detect prophetic register from stylometric
features alone, then tests whether the classifier transfers to non-biblical
prophetic/oracular literature (Sibylline Oracles, 1 Enoch, Zoroastrian
eschatological texts). If it transfers, that's evidence "prophetic register"
is a cross-cultural genre signal, not an artifact specific to biblical
Hebrew/English. If it doesn't, that's informative too.

This is a computational-linguistics / stylometry project. It does not
attempt to evaluate, prove, or adjudicate any prophecy's fulfillment or any
tradition's theological claims — it measures textual style. In particular,
the transfer corpora (1 Enoch, Sibylline Oracles, Bahman Yasht) are used
as *linguistic comparison texts only*: they are non-canonical by design —
that's what makes them a transfer test — and their inclusion implies no
claim about their truth, inspiration, or scriptural status. (See
`docs/study-notes/enoch.md` on why Jude quoting 1 Enoch 1:9 doesn't
canonize 1 Enoch.)

## Status

**v1 results: [docs/results-v1.md](docs/results-v1.md)**, a one-page answer with every
number read against the noise floor. In short: prophetic register is detectable inside
the canon (macro-F1 0.62, passage-held-out), 1 Enoch's opening theophany reads as
prophetic far above noise under every recommended model, Sibylline Oracles is marginally
above noise, and Bahman Yasht doesn't transfer. The rest of this section is the history.

Data, seed set (510 hand-labeled verses), feature extraction, and a
classifier evaluated across four feature sets and two sampling methods
(mechanical chunking and hand-picked pericopes) are all in place — see
`docs/context/status.md` for the current snapshot and `docs/classifier.md`
for the full methodology and results. Best result so far: 1 Enoch's
opening theophany (ch. 1 vv. 1-8) scores 70-90% prophetic across all four
feature sets — the project's most robust transfer evidence. (1 Enoch 1:9,
the verse Jude 1:14-15 quotes, is excluded from all analysis at the
project owner's direction; the result above doesn't depend on it.)
Sibylline Oracles is plurality-prophetic under the recommended feature
set; Bahman Yasht increasingly reads as a genuine "doesn't transfer" case.
The overall transfer question remains open — see `docs/classifier.md` for
the full accounting.

**Passage-grouped CV (2026-12-03):** cross-validation now holds out whole passages
(book + chapter) instead of single verses, because neighbouring verses leaked across
folds. CV scores fell to 0.53-0.62 macro-F1 (full model 0.69 → 0.55; normttr, the
recommended set, 0.66 → 0.62 and now the best saved model). Every feature set now saves
logistic regression rather than picking LR vs. SVM by a noise-level CV margin. The 1 Enoch theophany result still
holds, including after retraining without the Micah 1:3-4 / Nahum 1:2-8 verses that echo
it (normttr 8/10, survives Bonferroni). See [docs/classifier.md](docs/classifier.md).

**Null control (2026-11-23):** `src/null_control.py` measures how often the models call
random KJV word salad or shuffled verses "prophetic". The answer is 23-37%, not 0, and
that floor now replaces 0% as the comparison point. The 1 Enoch theophany pericope clears
it with Bonferroni correction. Under mechanical chunking, only Sibylline Oracles does. See
[docs/null-control.md](docs/null-control.md).

**Structural features (2026-11-23):** order-sensitive features (POS bigrams,
clause-initial verb/conjunction patterns, verb-subject inversion) separate the three
classes at macro-F1 0.527 *from structure alone* (passage-grouped CV). So register has a measurable
structural component in the canon. That signal doesn't yet transfer measurably, partly
because a modern parser reads KJV poetic inversion like noise. See
[docs/structural-features.md](docs/structural-features.md).

## Project scope (v1)

- **Language**: English only (KJV). Hebrew morphological features (e.g.
  parallelism detection via MACULA) are a planned v2 extension, not in v1.
- **Labeling unit**: verse/pericope level, not chapter/book level — genre
  shifts within chapters (a narrative chapter can contain an embedded
  oracle), so labels need to be fine-grained enough to not conflate the two.

## Label scheme

Three classes, hand-curated seed set (not derived from any existing
copyrighted genre outline — see [docs/data-sources.md](docs/data-sources.md)):

- **Prophetic** — oracle/judgment-speech passages: divine-speech-formula
  passages ("thus saith the LORD", "the word of the LORD came unto...") from
  Isaiah, Jeremiah, Ezekiel, and the Minor Prophets, plus the classic
  messianic prophecy set (Isaiah 53, Micah 5:2, Psalm 22, Zechariah 9:9,
  Daniel 9:24-27, etc.).
- **Narrative** — prose narrative with no embedded oracle: Ruth, Esther,
  patriarchal narrative in Genesis, historical narrative in Kings/Chronicles
  (oracle-bearing verses excluded even within narrative books).
- **Law/wisdom** — Leviticus, Proverbs. A third bucket so the classifier
  learns "prophetic vs. everything else," not just "prophecy vs. story."

## Features (planned)

**General stylometric** (reusing the approach from
[kjv-stylometry-repo](../kjv-stylometry-repo)):
- Function-word frequency ratios
- Sentence/clause length distribution
- POS n-gram frequencies
- Type-token ratio / lexical diversity

**Prophetic-register-specific** (new to this project):
- Divine-speech-formula density
- Imperative / future-tense verb density
- Second-person direct-address density
- Vocative / apostrophe frequency ("O Israel", "O daughter of Zion")
- Poetic parallelism markers (v2, Hebrew-dependent — see MACULA note above)

**Structural / order-sensitive** (added 2026-11-23, `src/structural_features.py`):
- POS-bigram rates, clause-initial verb/conjunction/subject rates, verb-subject
  inversion, first-verb position, dependency distance

## Comparison / transfer-test corpora

See [docs/data-sources.md](docs/data-sources.md) for the full sourcing
research, license status, and URLs. Summary:

| Corpus | Status | Source |
|---|---|---|
| Sibylline Oracles (Terry, 1890) | Ready — public domain | sacred-texts.com |
| 1 Enoch (Charles, 1913) | Ready — public domain | sacred-texts.com / Wikisource |
| Bahman Yasht (West, 1897) | Ready — public domain | sacred-texts.com |
| Sefaria (Talmud/Midrash) | Usable, per-document license check required | Sefaria-Export (GitHub) |
| Dead Sea Scrolls | Blocked — all quality translations copyrighted | n/a |
| Delphic Oracle / Oracle of the Potter | Weak — no consolidated source, would require hand-assembly from Herodotus/Plutarch | stretch goal |

## Repo layout

```
data/           raw text (gitignored where third-party/large; small public-domain
                comparison texts may be vendored directly)
src/            feature extraction, labeling, classifier, transfer-eval scripts
notebooks/      exploratory analysis
results/        classifier metrics, figures
docs/           data-sourcing notes, seed-set definitions
```

## Related repos

- [kjv-stylometry-repo](../kjv-stylometry-repo) — NT authorship stylometry
  pipeline this project borrows conventions from (function-word list,
  chunking, PCA/permutation-test utilities).
- [macula-hebrew](../macula-hebrew) — Hebrew morphological data, planned
  source for v2 parallelism features.

## License

MIT (this repo's code). Source texts retain their own public-domain status
per translator/date — see docs/data-sources.md for per-corpus notes.
