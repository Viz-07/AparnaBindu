# Rewrite proposal — no further training required

## Working title

**Reading a Kolam Image: Structure, Confidence, Cost, and Error Geography in Heritage Image Classification**

Alternative titles:

- **What Does a Kolam Image Tell Us? Accuracy, Confidence, Cost, and Meaning in Heritage Image Classification**
- **A Kolam Image Is Not One Number: Structure, Confidence, Cost, and Error Geography in Heritage Image Classification**
- **How Should a Kolam Image Be Read? Accuracy, Confidence, Cost, and Meaning in Heritage Image Classification**

## Core idea

Reframe the paper from “which model wins?” to **“what dimensions of a Kolam image do we need to examine before trusting a classifier?”**

The four dimensions:

1. **Structural / visual**
   - motif geometry, line continuity, symmetry, fine-grained motif confusions.
2. **Decisional / statistical**
   - accuracy, paired model differences, fold and seed variability.
3. **Operational / deployment**
   - parameter count, latency, input resolution, calibration, selective prediction.
4. **Cultural / interpretive**
   - supergroup crossings, failure cases, label ambiguity, human review needs.

## Main-model set

Use the anchor plus the strongest seven challengers:

- `convnext_tiny`
- `msstat_convnext`
- `dca_convnext`
- `gabor_convnext`
- `convnext_nano`
- `sym_convnext`
- `taxo_convnext`
- `kolam_hybrid`

Keep the following as brief baseline mentions only:

- `convnext_tiny_224`
- `vit_small`
- `efficientnet_b4`
- `efficientnet_b0`

Move the reimplementation-heavy discussion out of the main narrative.

## Suggested structure

1. **Introduction — why one accuracy number is insufficient for Kolam**
2. **Data and duplicate-aware protocol**
3. **Eight-model comparison**
4. **Dimension 1: structural discrimination**
   - per-class recall
   - confusion structure
   - motif-level difficulty
5. **Dimension 2: confidence and decision behaviour**
   - calibration
   - selective prediction
   - uncertainty
6. **Dimension 3: cost and operating point**
   - parameters, latency, resolution
   - practical deployment implications
7. **Dimension 4: cultural and interpretive error geography**
   - supergroup crossings
   - explainability
   - ambiguous cases
8. **Discussion**
   - what this means for heritage image datasets
   - what a heritage-aware classifier should report
9. **Limitations**
   - one dataset, scraped provenance, label ambiguity, no external holdout yet.

## No-training requirements

Use only existing results.

Do **not** claim:

- a new method,
- a new dataset,
- new training results,
- a state-of-the-art score,
- a definitive seed-stability conclusion.

Do **claim**:

- a multi-dimensional reading of an existing benchmark,
- the value of separating accuracy from confidence, cost, and cultural error structure,
- the usefulness of the existing duplicate-aware protocol,
- a practical checklist for heritage image classification.

## Target journals

- ACM Journal on Computing and Cultural Heritage (JOCCH)
- Journal on Computing and Cultural Heritage / cultural-heritage computing journals
- Heritage Science / npj Heritage Science if framed culturally
- Applied AI venues that accept dataset/benchmark/case-study papers
- MDPI Heritage / Applied Sciences only if framing remains serious rather than purely descriptive
