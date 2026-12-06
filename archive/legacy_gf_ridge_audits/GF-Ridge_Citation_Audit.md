# GF-Ridge — Citation audit for V6

Date: 3 December 2026. Audited the 29 numbered references in V5 against publisher, PubMed, DBLP, CVF, dataset and other bibliographic records. The project BibTeX contains only 26 entries and seven explicit DOI fields; it is not synchronized with V5. All 29 cited works/resources were identifiable in retrieved records; this is a metadata audit, not a claim that all paywalled full texts were read. Direct DOI resolution was attempted for 26 DOI-bearing entries; the web interface returned successful redirects for four and access errors for 22, despite matching bibliographic records. The access errors do not prove broken DOI registration. Retest direct links from the authors' browser and retrieve full texts through authorized channels before final signoff.

## Existing V5 references

| V5 # | Record | DOI or canonical identifier | Recommendation |
|---:|---|---|---|
| 1 | Yang & Li, 2010, sparse-representation fusion | [10.1109/TIM.2009.2026612](https://doi.org/10.1109/TIM.2009.2026612) | Verified DBLP/IEEE metadata; replace in general related work with recent evidence unless historical origin is needed. |
| 2 | Das & Kundu, 2012, NSCT/PCNN | [10.1007/s11517-012-0943-3](https://pubmed.ncbi.nlm.nih.gov/22825746/) | Verified; candidate to replace as historical background. |
| 3 | Li, Kang & Hu, 2013, GFF | [10.1109/TIP.2013.2244222](https://pubmed.ncbi.nlm.nih.gov/23372084/) | Keep as exact comparator's original publication, not origin of guided filter. |
| 4 | Bhatnagar, Wu & Liu, 2013, HVS framelet method | [10.1016/j.eswa.2012.09.011](https://www.sciencedirect.com/science/article/pii/S0957417412010652) | Verified; candidate to replace in general context. |
| 5 | Balasubramaniam & Ananthi, 2014, IFS fusion | [10.1016/j.inffus.2013.10.011](https://www.sciencedirect.com/science/article/abs/pii/S1566253513001401) | Verified; replace general discussion, cite Atanassov for IFS. |
| 6 | Tirupal et al., 2017, Sugeno IFS | [10.4218/etrij.17.0116.0568](https://onlinelibrary.wiley.com/doi/10.4218/etrij.17.0116.0568) | Verified; candidate to shorten/replace unless discussing particular method. |
| 7 | Liu et al., 2017, multi-focus CNN | [10.1016/j.inffus.2016.12.001](https://doi.org/10.1016/j.inffus.2016.12.001) | Verified; replace historical background. |
| 8 | Liu et al., 2017, medical fusion CNN | [10.23919/ICIF.2017.8009769](https://dblp.dagstuhl.de/rec/conf/fusion/LiuCCP17.html) | Verified; replace historical background. |
| 9 | Yin et al., 2019, NSST/PCNN | [10.1109/TIM.2018.2838778](https://dblp.dagstuhl.de/rec/journals/tim/YinLLC19.html) | Verified; candidate to replace. |
| 10 | Zhu et al., 2019, phase congruency/local Laplacian | [10.1109/ACCESS.2019.2898111](https://doi.org/10.1109/ACCESS.2019.2898111) | Correct V5 pages 20822–20833 to 20811–20824; corroborated by paper metadata. Replace if no specific historical need. |
| 11 | Zhang et al., 2020, IFCNN | [10.1016/j.inffus.2019.07.011](https://www.sciencedirect.com/science/article/pii/S1566253518305505) | Keep original tested comparator, exception to five-year rule. |
| 12 | Xu et al., 2022, U2Fusion | [10.1109/TPAMI.2020.3012548](https://pubmed.ncbi.nlm.nih.gov/32750838/) | Keep if relevant to related work; cited-only, not tested. Print year 2022, earlier DOI/online year. |
| 13 | Ma et al., 2022, SwinFusion | [10.1109/JAS.2022.105686](https://www.ieee-jas.net/article/doi/10.1109/JAS.2022.105686?pageType=en&viewType=HTML) | Keep tested comparator. |
| 14 | Tirupal et al., 2019, Yager IFS | [10.22111/IJFS.2019.4482](https://doi.org/10.22111/IJFS.2019.4482) | Corroborated by author's institutional CV and bibliographic record; publisher/direct access pending. Candidate to replace general background. |
| 15 | Patel et al., 2025, similarity measure for IFS | [10.1038/s41598-025-07831-8](https://www.nature.com/articles/s41598-025-07831-8) | Verified main reference; use Patel-derived baseline and distinguish authors' method vs independent reconstruction. |
| 16 | Xydeas & Petrovic, 2000, objective fusion performance | [10.1049/el:20000267](https://doi.org/10.1049/el:20000267) | Keep primary metric origin; specify implemented variant. |
| 17 | Simpson et al., 2019, MSD preprint | [arXiv:1902.09063](https://arxiv.org/abs/1902.09063) | Verified preprint; add/use official peer-reviewed MSD 2022 paper below, while preserving actual data accession. |
| 18 | Johnson & Becker, Whole Brain Atlas | [Harvard resource](https://www.med.harvard.edu/AANLIB/home.html) | Dataset source; no DOI identified, use stable URL/access date. Do not invent a DOI. |
| 19 | Gudbjartsson & Patz, 1995, Rician MRI noise | [10.1002/mrm.1910340618](https://pubmed.ncbi.nlm.nih.gov/8598820/) | Keep original noise model source. |
| 20 | IXI Dataset | [Brain Development](https://brain-development.org/ixi-dataset/) | Dataset source; no DOI identified, keep URL and access date. |
| 21 | Yao, Tan & Wang, 2025, CT-MRI dataset v1 | [10.5281/zenodo.17486320](https://zenodo.org/records/17486320) | Keep exact version used; published 30 Oct 2025. |
| 22 | Jie et al., 2024, MDHU | [10.1016/j.bspc.2023.105671](https://www.sciencedirect.com/science/article/pii/S1746809423011047) | Verified title and DOI despite noisy initial search. Retain; explicit prior noise-robust work. |
| 23 | Jin et al., 2025, CGCN-Fusion | [10.1016/j.compeleceng.2025.110359](https://www.sciencedirect.com/science/article/pii/S0045790625003027) | Keep if discussing noise-robust prior work; cited-only, checkpoint unavailable/unverified for our run. |
| 24 | Cheng et al., 2026, STFO-Diff | [10.1109/TNNLS.2026.3677123](https://pubmed.ncbi.nlm.nih.gov/41894205/) | Verified through PubMed: 37(10), 5772–5786. Cite as literature, not tested. Avoid claiming it evaluates our noise protocol. |
| 25 | Dabov et al., 2007, BM3D | [10.1109/TIP.2007.901238](https://doi.org/10.1109/TIP.2007.901238) | Original algorithm; not tested. Remove gratuitous reference or explicitly mark proposed future comparator. |
| 26 | Buades, Coll & Morel, 2005, NLM | [10.1109/CVPR.2005.38](https://doi.org/10.1109/CVPR.2005.38) | Keep as original denoising baseline; missing from project BibTeX. |
| 27 | Tan et al., 2026, CT-MRI data descriptor | [10.1038/s41597-026-08901-w](https://www.nature.com/articles/s41597-026-08901-w) | Verified publisher; published 25 Nov 2026. Keep alongside exact Zenodo v1 accession. Missing from project BibTeX; import full author metadata. |
| 28 | Zhao et al., 2023, CDDFuse | [10.1109/CVPR52729.2023.00572](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_CDDFuse_Correlation-Driven_Dual-Branch_Feature_Decomposition_for_Multi-Modality_Image_Fusion_CVPR_2023_paper.html) | Keep official tested comparator, add DOI. |
| 29 | Zhao et al., 2024, EMMA | [10.1109/CVPR52733.2024.02448](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_Equivariant_Multi-Modality_Image_Fusion_CVPR_2024_paper.html) | Keep official tested comparator, add DOI. |

## Foundational references to add or explicitly reconcile

These are not recent literature substitutes; they provide attribution to the origin or exact algorithm used. Older references are justified by the supervisor's original-concept exception. Use the version actually implemented; verify full-text applicability before final manuscript approval.

| Concept / use | Original or relevant primary source | Identifier |
|---|---|---|
| Guided filter mathematics, Sec. 3.5 | He, Sun & Tang, Guided Image Filtering, TPAMI 2013 | [10.1109/TPAMI.2012.213](https://pubmed.ncbi.nlm.nih.gov/23599054/) |
| Ridge estimator, Sec. 3.4 | Hoerl & Kennard, Ridge Regression: Biased Estimation for Nonorthogonal Problems, Technometrics 1970 | [10.1080/00401706.1970.10488634](https://www.tandfonline.com/doi/abs/10.1080/00401706.1970.10488634) |
| Intuitionistic fuzzy sets, Sec. 3.1 | Atanassov, Intuitionistic Fuzzy Sets, 1986 | [10.1016/S0165-0114(86)80034-3](https://doi.org/10.1016/S0165-0114(86)80034-3) |
| High-pass MAD noise estimate, Sec. 3.2 | Donoho & Johnstone, Ideal Spatial Adaptation by Wavelet Shrinkage, 1994 | [10.1093/biomet/81.3.425](https://doi.org/10.1093/biomet/81.3.425) |
| SSIM | Wang, Bovik, Sheikh & Simoncelli, Image Quality Assessment: From Error Visibility to Structural Similarity, 2004 | [10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861) |
| MS-SSIM | Wang, Simoncelli & Bovik, Multiscale Structural Similarity, 2003 | [10.1109/ACSSC.2003.1292216](https://www.cns.nyu.edu/~lcv/pubs/makeAbs.php?loc=Wang03b) |
| VIF / pixel-domain implementation | Sheikh & Bovik, Image Information and Visual Quality, 2006 | [10.1109/TIP.2005.859378](https://pubmed.ncbi.nlm.nih.gov/16479813/) |
| FMI context only | Haghighat, Aghagolzadeh & Seyedarabi, non-reference fusion metric based on feature MI, 2011 | [10.1016/j.compeleceng.2011.07.012](https://github.com/mhaghighat/fmi) |
| Bilateral filter baseline | Tomasi & Manduchi, Bilateral Filtering for Gray and Color Images, 1998 | [10.1109/ICCV.1998.710815](https://doi.org/10.1109/ICCV.1998.710815) |
| Entropy / MI fundamentals | Shannon, A Mathematical Theory of Communication, 1948 | [10.1002/j.1538-7305.1948.tb00917.x](https://onlinelibrary.wiley.com/doi/10.1002/j.1538-7305.1948.tb00917.x) |
| SF | Eskicioglu & Fisher, Image Quality Measures and Their Performance, 1995 | [10.1109/26.477498](https://dblp.dagstuhl.de/rec/journals/tcom/EskiciogluF95.html) |
| Wilcoxon signed ranks | Wilcoxon, Individual Comparisons by Ranking Methods, 1945 | [10.2307/3001968](https://www.jstor.org/stable/3001968) |
| Multiple testing | Holm, A Simple Sequentially Rejective Multiple Test Procedure, 1979 | [10.2307/4615733](https://www.jstor.org/stable/4615733) |
| Bootstrap | Efron, Bootstrap Methods: Another Look at the Jackknife, 1979 | [10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552) |
| Official MSD dataset paper | Antonelli et al., The Medical Segmentation Decathlon, Nature Communications 2022 | [10.1038/s41467-022-30695-9](https://doi.org/10.1038/s41467-022-30695-9) |

Important metric caveat: do not cite Studholme/Hill/Hawkes (1999) as the exact normalization used in this repository; their overlap-invariant measure is (H1+H2)/H12, whereas the implementation uses 2MI/(H1+H2). Write the exact formula and separately identify the origin of symmetric normalization before making an origin claim. Similarly, `FMI_grad` is a Sobel-gradient histogram NMI proxy, not the original Haghighat FMI algorithm. Verify the exact SSIM/VIFP and SF implementation variants rather than implying source-author software was used.

## Recent literature candidates (2022–2026)

Replace broad historical background with the following verified relevant candidates only when their content supports the sentence. These are not benchmarked models unless the original experiments included them.

| Reference | Identifier | Why consider |
|---|---|---|
| Moghtaderi et al., 2024, multilevel guided filtering | [10.1098/rsos.231762](https://pubmed.ncbi.nlm.nih.gov/38601031/) | Most directly relevant to guided-filter medical fusion; discuss overlap and distinctions. |
| Zhao et al., 2024, three-scale decomposition and structure similarity balanced optimization | [10.1016/j.bspc.2024.106358](https://www.sciencedirect.com/science/article/pii/S1746809424004166) | Recent decomposition and structure-guided selection precedent. |
| Ibrahim, 2026, comprehensive survey of multi-modality medical image fusion | [10.1186/s12880-026-02555-1](https://pubmed.ncbi.nlm.nih.gov/42449238/) | Recent overview and challenges; replace general older background, not primary algorithm attribution. |
| Han, Liu & Wang, 2026, comprehensive review of multimodal medical image fusion | [10.3390/s26165067](https://pubmed.ncbi.nlm.nih.gov/42655376/) | Recent evaluation and literature coverage; check relevance to specific statements. |

MDHU, CGCN-Fusion, STFO-Diff, CDDFuse, EMMA and Patel already provide relevant recent primary material. Five-year policy should not remove older original papers for actual comparator algorithms, datasets, metrics, or concepts; explain such exceptions to supervisor. Do not add articles solely to meet a count.

## Final reference tasks

1. Reconcile the 26-entry BibTeX with V5 references 1–29 and import the above primary references. Use verified metadata, not reconstructed titles. Correct #10 page range, include the actual dataset and full author metadata for #27, and use recent peer-reviewed MSD source with the accession actually used. Renumber only after the author revises text.
2. Check full-text claim support, especially exact Patel implementation/alpha range, medical contrast claims, metric conventions, and registration methods (including Mattes MI). Mark literature-only comparators as such. Validate any new references at publisher/registry before use.
3. For the public reference folder, publish a bibliography and DOI/publisher links; include full-text PDFs only when the copyright/license permits public redistribution. Keep other authorized copies in a private folder. Do not assume all open PDFs may be redistributed or adapted.
4. Run final DOI click-through from a normal browser and confirm journal reference format after target journal selection. The audit's metadata confirmation is complete for the existing set, but direct-link click-through and full-text relevance signoff remain open.
