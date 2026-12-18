> Canvas submission: the final report (PDF and Word) is in the root of this zip. The separate part reports are in the GitHub repository (folder `report/`).

<!--
Student ID: 223102401 | Full Name: Salma Abdelhamid
Student ID: 223104903 | Full Name: Mariam Mahmoud
Student ID: 223106159 | Full Name: Farah Mohamed
-->
# AIE425 Assignment 1 - Neighborhood CF & Clustering in CF (Group 15)

Team: Salma Abdelhamid (223102401), Mariam Mahmoud (223104903), Farah Mohamed (223106159)

## Dataset
MovieLens 1M - https://grouplens.org/datasets/movielens/ (direct: https://files.grouplens.org/datasets/movielens/ml-1m.zip)
Files in `dataset/`: `ratings.dat`, `movies.dat`, `users.dat`, `README`.
Statistics: 6,040 users, 3,706 rated items (3,883 in catalog), 1,000,209 ratings, scale 1-5, sparsity 95.53%.

## How to run (Python 3, Visual Studio Code)
```
pip install -r requirements.txt
cd section1_statistical_analysis
python part1_rating_distribution.py
python part2_corating_evidence.py
cd ../section2_neighborhood_cf/user_based
python case1_similarity_ranking_reversal.py
cd ../significance_weighting
python case2_discount_factor.py
cd ../user_based
python case3_neighborhood_size.py
cd ../item_based
python case1_adjusted_cosine.py
python case2_item_significance_weighting.py
python section2_consolidated.py
cd ../../section3_clustering_cf/kmeans
python part1_kmeans_clustering_cf.py
cd ../neighbor_preservation
python part2_missing_neighbor_problem.py
cd ../complexity
python part3_computational_complexity.py
cd ../final_decision
python part4_final_engineering_decision.py
```
Outputs (CSV, PNG, log, JSON) are written to the matching folder under `results/`. Random seed = 425.
Tie rule (Q1.1): if a user has several equally frequent ratings, the highest one is used as the mode, so results are identical on every pandas version.
All paths are relative to the script location.

## Handoff status
**Done - Section 1, Part 1 (Track A, Salma Abdelhamid, 223102401)**
- Code: `section1_statistical_analysis/part1_rating_distribution.py`
- Results: `results/section1/` (tables t1-t8, figures, `section1_part1_log.txt`, `section1_part1_summary.json`)
- Report text for this part: `report/AIE425_Assignment 1_section1_part1 Group15_Report.docx` (+ PDF copy)

## Repository structure and shared code
- `utils/` holds the functions that are shared by several parts and are imported by the scripts (no code is copied between parts):
  `common.py` (seed, logger, CSV saving), `clustering.py` (K-means from Lecture 10 implemented with NumPy), `similarity.py` (rating model, raw/mean-centered/Pearson similarity, discounting, candidate ranking).
  The scripts add the project root to the Python path with relative paths, so no path is absolute.
- Core algorithms (similarities, discounting, prediction, K-means, silhouette, NP@10) are implemented in this repository with NumPy and pandas; no machine-learning library is used.
- The 80/20 split is created once by `section1_statistical_analysis/part2_corating_evidence.py` (seed 425) and saved in `results/section1/`. The scripts re-use these files so that every section works on the same data; delete `split_train.csv` and `split_test.csv` only if a new split is wanted (all later results would then change).
- Dependencies: `pip install -r requirements.txt` (numpy, pandas, matplotlib).

## Final report
`report/AIE425_Assignment 1_Group15_Report.docx` (+ PDF) is the merged report; the part reports in the same folder are its sources.

## Section 3, Part 1 (Track C, Mariam Mahmoud, 223104903) - done
- Code: `section3_clustering_cf/kmeans/part1_kmeans_clustering_cf.py`
- Results: `results/section3/kmeans/`
- Report: `report/AIE425_Assignment 1_section3_part1 Group15_Report.docx` (+ PDF)
- Settings reused by Parts 2-4: K = 15, mean-centered cosine, beta = 40, k = 20; labels in `p1_cluster_labels.csv`.
- AI assistance (Claude, Anthropic) was used for the code and draft text of this part.

## Section 3, Part 3 (Track A, Salma Abdelhamid, 223102401) - done
- Code: `section3_clustering_cf/complexity/part3_computational_complexity.py` (run after Parts 1 and 2; about 5 minutes; reads `results/section3/kmeans/` and `results/section3/neighbor_preservation/n2_summary.json`).
- Results: `results/section3/complexity/` (tables p3_t1 ... p3_t10, p3_q312, figures, `p3_log.txt`, `p3_summary.json`, `p3_consistency_with_parts1_2.csv`).
- Report: `report/AIE425_Assignment 1_section3_part3 Group15_Report.docx` (+ PDF).
- Settings: K = 15 (grid 5-50), mean-centered cosine, beta = 40, k = 20; relaxation p = 2, m = 10 (Part 2). Accuracy and coverage reproduce Parts 1 and 2 exactly.
- Timings are measured on one run and change a little between runs and machines; the report quotes the values saved in `results/section3/complexity/`.
- AI assistance (Claude, Anthropic) was used for the code and draft text of this part.
- Still to be done by the group: cover page, executive summary, references.

## Section 3, Part 4 (Track D, whole group) - done
- Code: `section3_clustering_cf/final_decision/part4_final_engineering_decision.py` (run after Parts 1-3; about 2 minutes; reads the saved results of Parts 1-3).
- Results: `results/section3/final_decision/` (`p4_t2_comparison_table.csv`, bootstrap, decision sensitivity, K sweep, `p4_accuracy_vs_cost.png`, `p4_log.txt`, `p4_summary.json`).
- Report: `report/AIE425_Assignment 1_section3_part4 Group15_Report.docx` (+ PDF).
- Recommendation: boundary-relaxed clustering user CF (K = 15, p = 2, m = 10) under a 3% MAE tolerance; global user-based CF if accuracy is the only priority. All four configurations are evaluated on the same 1,394 eligible pairs.
- AI assistance (Claude, Anthropic) was used for the code and draft text of this part.
"# AIE425-Assignment-Group-15-" 
