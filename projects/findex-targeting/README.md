# Are financial inclusion policies targeting the right people?

Demographic rules versus model-based targeting of the unbanked. Shailaja Lohiya, Barcelona School of Economics, December 2026.

**[Read the report (PDF)](report.pdf)** or go to the [R script](findex_targeting.R).

## Question

At the same programme size, how many unbanked adults does each common demographic rule reach, compared with a prediction model?

## Answer

A random forest reaches 10 to 18 percentage points more of the unbanked than each of six demographic rules, with the same number of people selected in each economy. A logistic regression comes within 1.1 points of the forest, so most of the gain comes from using better information, not a more complex algorithm.

| Rule | Unbanked reached by rule (%) | Reached by random forest (%) | Gain (points) |
| --- | ---: | ---: | ---: |
| Women | 60.9 | 78.9 | 18.0 |
| Rural adults | 67.1 | 82.6 | 15.5 |
| Poorest 40% | 44.0 | 57.0 | 13.1 |
| Young adults 15–24 | 29.0 | 41.9 | 12.9 |
| Poor rural adults | 32.3 | 43.7 | 11.3 |
| Poor women | 27.6 | 37.9 | 10.3 |

Test set of 18,377 adults, of whom 6,701 are unbanked. Unweighted. Gains are computed before rounding.

![Share of unbanked adults reached at every programme size](figures/fig4_targeting_curve.png)

## Method

1. Clean the Global Findex 2025 microdata: 91,901 adults in the 90 economies that received the full questionnaire. Drop every variable that reveals account ownership.
2. Split respondents 60/20/20 into training, validation and test sets, stratified by economy and account status.
3. Compare logistic regression, elastic net, a classification tree and a random forest. Test AUC is 0.814, 0.814, 0.783 and 0.826.
4. For each rule and economy, let the model select as many adults as the rule does, then compare who is reached.
5. Check the result with ten easy-to-observe variables in all 140 economies, and by predicting economies that were left out of training.

## Limits

The analysis predicts who is unbanked. It does not show who would open or use an account if targeted. Shares are unweighted sample shares, and several strong predictors come from survey answers that a government may not hold.

## Reproduce it

The microdata are not in this repository. They belong to the World Bank and are available from its Microdata Library.

1. Download the Stata file from <https://microdata.worldbank.org/catalog/7860>. It is named `findex_microdata_2025_labelled_update112425.dta`.
2. Save it in `Data/Raw/`.
3. Open `findex_targeting.R` in RStudio, set the working directory to this folder and source the script.

The script installs any missing packages (haven, glmnet, rpart, rpart.plot, ranger, ggplot2, scales) and writes results to `Output/`. It was developed in R 4.4.2 with fixed seeds.

| Path | Contents |
| --- | --- |
| `findex_targeting.R` | The full analysis, from cleaning to robustness checks |
| `report.pdf` | The written report |
| `figures/` | Figures, named by their number in the report |
| `tables/` | Result tables in CSV |

## Data citation

Klapper, L., Singer, D., Starita, L. and Norris, A. (2025). *The Global Findex Database 2025: Connectivity and Financial Inclusion in the Digital Economy.* Washington, DC: World Bank. Reference ID WLD_2024_FINDEX_v02_M. <https://doi.org/10.48529/bk9n-8r43>
