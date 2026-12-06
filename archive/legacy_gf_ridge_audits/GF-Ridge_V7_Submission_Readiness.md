# GF-Ridge V7 — author review and submission checklist

**Status:** internal draft, not approved for submission. V6 remains unchanged. Date: 4 December 2026.

## 1. Revision and evidence log

| Change | Evidence and status |
|---|---|
| Abstract shortened to 175 whitespace-delimited words; six keywords | Revised from V6; no claim of broad clinical benefit. |
| A3, A4 and A5 regularization | Verified against `src/fusion/gf_ridge.py`, `compute_ablation_detail`. A3 uses raw MAD, A4/A5 use threshold-subtracted MAD. |
| Denoising controls | Verified against `src/baselines/denoise_then_fuse.py`: per-source gate, bilateral configuration and NLM patch/search/bandwidth included. |
| Multicase CPU benchmark | Existing `results/timing/phase3c_timing_summary.csv` and environment JSON; five cases per cohort, data not rerun. |
| Phase 4C target-specific NMI | Existing `results/patient_scores/phase4c_target_nmi_per_slice.csv`: GFF NMI >0.999999 on 208/315 IXI and 114/525 CT–MRI records. A new CPU diagnostic (`audit_gff_phase4c.py`, `GF-Ridge_GFF_NMI_Diagnostic.csv`) reran GFF and A5 on all 840 original slice-condition instances. All 322 near-unity GFF outputs matched the clipped corrupted target at every pixel within 10⁻¹⁰; base and detail mean foreground target weights exceeded 0.999999. Archived target NMI parity was 1.11e−16. Foreground-only shifts (GFF: +0.7342/+0.5149; A5: −0.0485/−0.0610, IXI/CT–MRI) confirm sign persistence, not causal noise removal. |
| Tables and figures | All 18 tables and nine embedded figures retained; CT–MRI A5 VIF in Table 7 corrected from 0.1573 to 0.1574 using full-precision value 0.15735000430974277 in Phase 3B, consistent with Table 13. All other table cells unchanged; 36 references retained. |
| Writing | Reduced redundant rhetoric; retained necessary limitations, significance and numerical uncertainty. |

### Remaining scientific checks before the author signs off

1. The GFF output/weight-map comparison and foreground-only sensitivity rerun are complete; the new measurements are descriptive, and original primary results remain unchanged. Authors should review the diagnostic source and verify the interpretation. No parameter was tuned or selected from these data.
2. Inspect primary references and exact checkpoint/preprocessing documentation for each comparator. Confirm that all method parameters, sample sizes, random seeds and statistical families correspond to the archived experiments. Retain the Harvard exploratory designation. If a new experiment is performed, archive config, log, inputs and patient-level output separately.
3. Check numerical claims against the evidence archive. The earlier V5 audit matched 368 numerical table checks. V7 preserves V6 table cells except the single documented CT–MRI VIF rounding correction; it is not a fresh GPU run or proof of clinical validity.

## 2. Independent reviewer workflow (not yet executed)

Use at least two independent tools, for example Perplexity and Claude/Gemini, only after supervisor approval and checking the service's privacy/data-retention terms. Use an approved anonymized review copy; do not share patient data, restricted images, credentials, raw private datasets, or author-identifying details. AI feedback is not real peer review. Do not copy the suggested prose: the authors should implement edits themselves, record reasons and verify the data.

**Prompt to use unchanged in each review round:**

> Act as a demanding reviewer of a Q1 journal in medical image processing. Review this manuscript for scientific validity, strength of novelty, experimental design, reproducibility, comparator fairness, data leakage, statistical inference, unsupported claims, citation integrity and academic clarity. Give a recommendation (reject, major revision, minor revision, accept) with a prioritized issue list. For each issue, identify exact section/table/figure, quote only the minimum relevant phrase, explain the risk, propose a concrete author-led correction or validation, and distinguish confirmed defects from speculative concerns. Do not invent experimental results, references or DOI links. Specifically test the incremental contribution of Ridge versus guided filtering, the post-hoc nature of Phase 4, the GFF near-unity NMI, simulated versus clinical noise, and the limitations of clean-source metrics. Check bibliography against authoritative sources where available. State what you could not verify. No rewriting the entire paper.

**Second-round prompt:** Use the same text above, provide the manually revised manuscript and the previous review, and ask the tool to identify closed, partially closed and unresolved issues with evidence. Repeat only until genuine issues are addressed; no promise of acceptance.

Keep the author-approved pre-format version, the reviewer reports, and a response matrix (issue, revision, location, evidence, reviewer status, author signoff).

## 3. Journal selection and formatting

Provisional candidate: *Biomedical Signal Processing and Control*, whose scope includes biomedical imaging, fusion and robustness; SCImago lists it as Q1 in Signal Processing in 2025. Do not equate SJR Q1 with JCR Q1: confirm the required ranking database/category with the supervisor. Official guide URL: https://www.sciencedirect.com/journal/biomedical-signal-processing-and-control/publish/guide-for-authors (direct fetch blocked in this review). Scope: https://shop.elsevier.com/subjects/journals/life-sciences?page=7&type=journals ; ranking: https://www.scimagojr.com/journalsearch.php?q=4700152237&tip=sid .

V7 is the pre-format draft. The abstract is 175 words; the journal's verified current limits, keywords, manuscript length, reference style, highlights, graphical abstract, figure resolution, anonymization policy and submission form must be checked in the actual guide after journal approval. Do not guess a page limit or declare format compliance prematurely. Keep a separate journal-formatted copy after step 4.

Suggested highlights for author review (each under 85 characters):

- Noise-aware base selection and gated detail filtering are evaluated.
- Frozen models transfer to two external cohorts without retraining.
- Guided detail filtering explains the largest external ablation gain.
- Hard selection reduces edge-transfer scores on unperturbed IXI images.

## 4. Reference and figure integrity

The accompanying reference index contains all 36 numbered citations, 34 DOI-bearing entries and two dataset links. Nine DOI redirects were observed in the current check; the remaining 25 DOI accesses were blocked by the retrieval interface, not proven invalid. IXI dataset page was accessible; Harvard access was blocked. Prior audit corroborated bibliographic metadata for the sources. Authors must click through all remaining direct DOI links and review each relevant full text. Original foundational concepts, exact tested algorithms, metrics and dataset citations are deliberate exceptions to the 2022–2026 literature rule. No paper should be added solely to increase reference count. The current project BibTeX still requires reconciliation against the index before final submission.

The nine figures identify their source in the captions: Fig. 1 implementation architecture; Figs. 2–6 original project results; Figs. 7–8 project-generated medical-image panels from cited datasets; Fig. 9 Phase 4B source-map analysis and IXI dataset. Document any data license/figure reuse permission. A Drive folder may contain metadata and legitimate publisher URLs publicly; upload actual PDFs only if redistribution rights permit. Keep private licensed copies private. Do not link an author-identifying folder in a double-anonymous manuscript.

## 5. Code and data availability / blind review

The manuscript includes data and code availability and AI-use disclosure. No public code release is claimed. Obtain the actual GitHub repository URL and journal's review policy. For double-anonymous review, a normal GitHub URL exposes the owner. A possible mechanism is an anonymized snapshot/proxy (https://github.com/tdurieux/anonymous_github); use only if permitted by the journal, project owner and service terms. Check the snapshot for user names, emails, organization names, absolute paths, commit logs, notebooks, badges, remotes, file metadata, API secrets and identifying links. Exclude restricted data and unlicensed pretrained weights; include manifests, permitted scripts, reproducibility instructions, results and licenses. Verify the review link in a logged-out session. Preserve the original canonical repository and history; no destructive rewrite. Do not publicly publish the research before supervisor consent.

## 6. Authorship and declarations (author to complete)

Current title-page names in source: Mina Montaser, Pola Samy, Kerolos Samir, Mohammed Yasser. Confirm all names, order, affiliations and eligibility. Supervisor requested corresponding author: confirm exact full academic name, designation and authorship; Assistant Professor, Faculty of Computers and Artificial Intelligence, Hurghada University, Egypt; noha.magdy.0066@csai.hurghada.edu.eg. Add to the author list only with authorship confirmation. Complete CRediT roles individually: conceptualization, methodology, software, validation, formal analysis, investigation, resources, data curation, writing (original draft), writing (review and editing), visualization, supervision, project administration, funding acquisition. Confirm ethics/consent requirements and each author's conflict and funding declaration; do not invent a no-conflict statement.

AI disclosure should accurately describe manuscript drafting, editorial review and language revision, and be updated to reflect actual tools used. Elsevier policy: https://www.elsevier.com/connect/updated-generative-ai-policies-for-journals-supporting-responsible-use-while-protecting-trust .

## 7. Similarity and AI-writing checks

No Turnitin report has been generated. Similarity and AI-writing indicators are separate. Use the institution's authorized Turnitin workflow and check how draft storage affects later similarity matches. Turnitin does not display exact percentages between 1 and 19% in current AI reports; it displays *% instead, owing to higher false-positive risk. Official guide: https://guides.turnitin.com/hc/en-us/articles/22774058814093-Using-the-AI-Writing-Report . A strict numerical 10% AI threshold cannot be certified from such a report. Do not optimize text to evade detectors or conceal AI assistance. Use the reports to investigate unattributed overlap, verify citations, and have authors rewrite based on their understanding. Never send an unpublished manuscript to an unknown third-party Facebook checker without checking confidentiality and consent.

## 8. Gate before sending anything to the journal

- [ ] Independent AI review and manual edits complete; author-approved version saved separately.
- [ ] GFF NMI inspection reviewed by authors and outstanding citation validation complete.
- [ ] All authors, corresponding author, CRediT, ethics, conflict and funding confirmed.
- [ ] Journal/ranking approved and current author guide checked; formatted manuscript and cover letter approved.
- [ ] Anonymous artifact checked if journal requires it; data/code statements updated with real links.
- [ ] Turnitin reports reviewed using approved access.
- [ ] Supervisor authorizes submission explicitly.
