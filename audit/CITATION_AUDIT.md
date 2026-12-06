# NA-SGF Citation & Reference Audit Report

## Executive Summary
- **Total in-text cited keys (`main.tex`):** 35
- **Total bibliography entries (`references.bib`):** 35
- **Total numbered references in `NA-SGF_Final_Manuscript.docx`:** 0
- **Uncited / orphan entries:** 0 (removed unused `Haghighat2011FMI` and `Eskicioglu1995SF` from `references.bib`)
- **Missing citation keys:** 0
- **Broken links/DOIs repaired:** 2
  - `Holm1979Sequential`: Broken JSTOR DOI `10.2307/4615733` (HTTP 404 on Crossref and `doi.org`) replaced with verified canonical JSTOR URL `https://www.jstor.org/stable/4615733` (`HTTP 200`).
  - `Johnson1999WholeBrainAtlas`: Broken URL `https://www.med.harvard.edu/AANLIB/home.html` (HTTP 404) updated to `https://www.med.harvard.edu/aanlib/` (`HTTP 200`).
- **Dataset web endpoints verified:** IXI (`HTTP 200`), Zenodo CT-MRI `10.5281/zenodo.17486320` (`ZENODO_OK`, 2025-10-30), Tan et al. 2026 (`10.1038/s41597-026-08901-w`, Crossref verified).
- **Verification method:** Live HTTP checks against Crossref REST API (`api.crossref.org/works/<doi>`), Zenodo REST API, and direct dataset/publisher endpoints.

## Synchronization Check: `NA-SGF_Final_Manuscript.docx` vs `references.bib`
- **Action required when regenerating Word `.docx` / `.tex`:**
  - Remove stale `[24] Johnson ... home.html` and `[34] Holm ... 10.2307/4615733` in `NA-SGF_Final_Manuscript.docx` and sync both URLs cleanly with `references.bib`.
  - Check exact Elsevier `elsarticle-num` numbering order across LaTeX and Word references.

## Reference-by-Reference Verification Table

| # | BibTeX Key | Year | Vol / Pages | DOI / URL | Verification Status | Notes |
|---|---|---|---|---|---|---|
| 1 | `Ibrahim2026Survey` | 2026 | 26 / 351 | `10.1186/s12880-026-02555-1` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 2 | `Han2026Review` | 2026 | 26 / 5067 | `10.3390/s26165067` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 3 | `Patel2025SimilarityIFS` | 2025 | 15 / 23548 | `10.1038/s41598-025-07831-8` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 4 | `Moghtaderi2024Multilevel` | 2024 | 11 / 231762 | `10.1098/rsos.231762` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 5 | `Zhao2024ThreeScale` | 2024 | 95 / 106358 | `10.1016/j.bspc.2024.106358` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 6 | `Xu2022U2Fusion` | 2022 | 44 / 502--518 | `10.1109/TPAMI.2020.3012548` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 7 | `Ma2022SwinFusion` | 2022 | 9 / 1200--1217 | `10.1109/JAS.2022.105686` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 8 | `Jie2024Huber` | 2024 | 88 / 105671 | `10.1016/j.bspc.2023.105671` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 9 | `Jin2025CGCN` | 2025 | 124 / 110359 | `10.1016/j.compeleceng.2025.110359` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 10 | `Cheng2026STFODiff` | 2026 | 37 / 5772--5786 | `10.1109/TNNLS.2026.3677123` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 11 | `Zhang2020IFCNN` | 2020 | 54 / 99--118 | `10.1016/j.inffus.2019.07.011` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 12 | `Zhao2023CDDFuse` | 2023 |  / 5906--5916 | `10.1109/CVPR52729.2023.00572` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 13 | `Zhao2024EMMA` | 2024 |  / 25912--25921 | `10.1109/CVPR52733.2024.02448` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 14 | `Tomasi1998Bilateral` | 1998 |  / 839--846 | `10.1109/ICCV.1998.710815` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 15 | `Buades2005NLM` | 2005 | 2 / 60--65 | `10.1109/CVPR.2005.38` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 16 | `Atanassov1986IFS` | 1986 | 20 / 87--96 | `10.1016/S0165-0114(86)80034-3` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 17 | `Donoho1994Wavelet` | 1994 | 81 / 425--455 | `10.1093/biomet/81.3.425` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 18 | `Immerkaer1996Noise` | 1996 | 64 / 300--302 | `10.1006/cviu.1996.0060` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 19 | `Hoerl1970Ridge` | 1970 | 12 / 55--67 | `10.1080/00401706.1970.10488634` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 20 | `He2013Guided` | 2013 | 35 / 1397--1409 | `10.1109/TPAMI.2012.213` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 21 | `Li2013GFF` | 2013 | 22 / 2864--2875 | `10.1109/TIP.2013.2244222` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 22 | `Antonelli2022MSD` | 2022 | 13 / 4128 | `10.1038/s41467-022-30695-9` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 23 | `Johnson1999WholeBrainAtlas` | 1999 | -- | `https://www.med.harvard.edu/aanlib/` | URL_OK (HTTP 200) | Fixed casing/path from `AANLIB/home.html` (404) |
| 24 | `IXIDataset` | 2010 | -- | `https://brain-development.org/ixi-dataset/` | URL_OK (HTTP 200) | Official Brain Development IXI portal verified live |
| 25 | `Yao2025ZenodoCTMRI` | 2025 | -- | `10.5281/zenodo.17486320` | ZENODO_OK | Zenodo REST API verified v1 record (2025-10-30) |
| 26 | `Gudbjartsson1995Rician` | 1995 | 34 / 910--914 | `10.1002/mrm.1910340618` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 27 | `Xydeas2000QABF` | 2000 | 36 / 308--309 | `10.1049/el:20000267` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 28 | `Wang2004SSIM` | 2004 | 13 / 600--612 | `10.1109/TIP.2003.819861` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 29 | `Wang2003MSSSIM` | 2003 | 2 / 1398--1402 | `10.1109/ACSSC.2003.1292216` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 30 | `Sheikh2006VIF` | 2006 | 15 / 430--444 | `10.1109/TIP.2005.859378` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 31 | `Shannon1948Entropy` | 1948 | 27 / 623--656 | `10.1002/j.1538-7305.1948.tb00917.x` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 32 | `Wilcoxon1945SignedRank` | 1945 | 1 / 80--83 | `10.2307/3001968` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 33 | `Efron1979Bootstrap` | 1979 | 7 / 1--26 | `10.1214/aos/1176344552` | CROSSREF_OK | Title, year, venue verified via Crossref REST API |
| 34 | `Holm1979Sequential` | 1979 | 6 / 65--70 | `https://www.jstor.org/stable/4615733` | URL_OK (HTTP 200) | Replaced HTTP-404 DOI `10.2307/4615733` with canonical JSTOR URL |
| 35 | `Tan2026CTMRI` | 2026 | -- | `10.1038/s41597-026-08901-w` | CROSSREF_OK | Online first (Scientific Data, Nov 2026); vol/pages unassigned |
