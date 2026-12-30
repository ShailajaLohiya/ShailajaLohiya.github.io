# Targeting financial inclusion: do demographic rules reach the unbanked?
# Foundations of Data Science, final project
# Shailaja Lohiya
# Program: ITFD, Barcelona School of Economics
#
# Data: Klapper, Singer, Starita and Norris (2025), The Global Findex Database 2025: Connectivity
# and Financial Inclusion in the Digital Economy, World Bank. Microdata Library, catalog 7860,
# https://microdata.worldbank.org/catalog/7860. The data are not in this
# repository: download the Stata file from that page and save it in Data/Raw/ (see README.md).
#
# Sections:
#   Setup    - packages, folders, data check, figure settings
#   Script 0 - data loading and cleaning
#   Script 1 - features and train/validation/test split; report Figure 1
#   Script 2 - logistic regression and penalised logistic regression; report Figure 7
#   Script 3 - decision tree and random forest; report Figures 3 and 6
#   Script 4 - cutoffs (validation) and final evaluation (test); report Figure 2
#   Script 5 - targeting: demographic rules versus model
#   Script 6 - hybrid targeting
#   Script 7 - robustness: all 140 economies, ten common variables
#   Script 8 - robustness: leave-countries-out

# Setup ----
packages <- c("haven", "glmnet", "rpart", "rpart.plot", "ranger", "ggplot2", "scales")
for (p in packages) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
}

library(haven)       # Stata files with value labels
library(glmnet)      # penalised regression
library(rpart)       # decision trees
library(rpart.plot)  # tree plots
library(ranger)      # random forests
library(ggplot2)     # figures
library(scales)      # axis labels

for (folder in c("Data/Raw", "Data/Processed", "Output/Models", "Output/Tables", "Output/Figures")) {
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
}

data_file <- "Data/Raw/findex_microdata_2025_labelled_update112425.dta"

if (!file.exists(data_file)) {
  stop("Data file not found. Download it from https://microdata.worldbank.org/catalog/7860 ",
       "and save findex_microdata_2025_labelled_update112425.dta in Data/Raw/")
}

# Figure settings shared by all scripts
fig_dir <- "Output/Figures/"

# Colour-blind-safe palette; every figure also carries text labels
col_blue      <- "#257de0"
col_orange    <- "#f47230"
col_aqua      <- "#00b894"
col_yellow    <- "#f2a600"
col_magenta   <- "#ee7fac"
col_red       <- "#ec4647"
col_lightblue <- "#9dc8f7"

model_cols <- c("Random forest"                 = col_blue,
                "Logistic regression"           = col_orange,
                "Penalised logit (Elastic Net)" = col_aqua,
                "Decision tree"                 = col_yellow)

theme_report <- theme_minimal(base_size = 12) +
  theme(panel.grid.minor    = element_blank(),
        plot.title          = element_text(face = "bold"),
        plot.title.position = "plot",
        plot.subtitle       = element_text(colour = "grey30"),
        legend.position     = "bottom",
        axis.title          = element_text(colour = "grey30"))

save_fig <- function(plot, file, width = 8, height = 5) {
  ggsave(paste0(fig_dir, file), plot, width = width, height = height, dpi = 300, bg = "white")
}

# Readable labels for dummy variable names (report Figure 7b)
nice_names <- function(x) {
  x <- gsub(" \\(excluding high income\\)", "", x)
  x <- gsub("For medical costs in case of a serious illness or accident", "medical costs", x)
  x <- gsub("For monthly expenses, such as food, housing, or bills", "monthly expenses", x)
  x <- gsub("For school or education fees", "school fees", x)
  x <- gsub("For their business", "business", x)
  x <- gsub("For their old age", "old age", x)
  x <- gsub("Some other reason", "other", x)
  single <- c(age = "Age", age_sq = "Age squared",
              female_poor = "Poor woman (interaction)", digital_access = "Smartphone + internet")
  prefix <- c(female = "Gender: ", education = "Education: ", income_q = "Income quintile: ",
              workforce = "Workforce: ", rural = "Area: ", region = "Region: ",
              internet_use = "Internet use: ", phone = "Phone: ", id = "ID: ", wage = "Wage: ",
              gov_support = "Government support: ", agri_payment = "Agricultural payment: ",
              dom_remit = "Domestic remittance: ", intl_remit = "International remittance: ",
              emergency_funds = "Emergency funds: ", disaster = "Disaster: ",
              main_worry = "Main worry: ", borrow_family = "Borrowed from family: ",
              savings_club = "Savings club: ")
  out <- x
  for (i in seq_along(x)) {
    if (x[i] %in% names(single)) {
      out[i] <- single[x[i]]
    } else {
      for (p in names(prefix)) {
        if (startsWith(x[i], p)) { out[i] <- paste0(prefix[p], substring(x[i], nchar(p) + 1)); break }
      }
    }
  }
  out
}

# Script 0 - data loading and cleaning ----
# Output: Data/Processed/findex_clean.rds (90 full-questionnaire economies)

df <- read_dta(data_file)

dim(df)
names(df)

table(df$account)
prop.table(table(df$account))

# Demographics; phone and internet; identity; income sources; vulnerability and informal finance
vars <- c("female", "age", "educ", "inc_q", "emp_in", "urbanicity", "regionwb",
          "con1", "con9", "internet_use", "con26", "con11", "con14", "con30c", "con21",
          "fin46", "fin50",
          "fin32", "fin33", "fin37", "fin42", "fh2", "fh2a",
          "fin24a", "fin24c", "fin45", "fin22b", "fin17c")

info <- data.frame(
  variable = vars,
  label    = sapply(df[vars], function(x) attr(x, "label")),
  missing  = round(colMeans(is.na(df[vars])), 3)
)

print(info, row.names = FALSE)

# 50 economies received a short questionnaire without income-source questions;
# fin32 (wage payment) is fully missing there and identifies the questionnaire version.
miss_by_econ <- tapply(is.na(df$fin32), df$economy, mean)

full_econ <- names(miss_by_econ)[miss_by_econ < 0.99]
length(full_econ)

# df is kept unchanged for the 140-economy robustness check (Script 7)
df90 <- df[df$economy %in% full_econ, ]
dim(df90)

# Target: unbanked = 1 if no account at a financial institution or mobile money provider
df90$unbanked <- 1 - df90$account

table(df90$unbanked)
prop.table(table(df90$unbanked))

# Kept: target, economy, survey weight (descriptive use only) and candidate predictors.
# Dropped: variables that reveal account ownership or are asked only of account holders or
# only of the unbanked (account_fin, account_mob, dig_account, fin2, fin10, fin3-fin9b,
# fin11a-f, fin17a-b, fin22a, fin22a_1, fin25-fin31, fin34a-d, fin39a-d, fin43a-d,
# anydigpayment, merchantpay_dig and constructed indicators such as borrowed, saved,
# receive_wages, receive_transfers, receive_pensions, receive_agriculture, pay_utilities,
# domestic_remittances); fin50 (about 70% missing); con11, con14, con21, con26, con30c
# (not asked in 15 of the 90 economies and asked only of phone or internet users).
keep <- c("unbanked", "economy", "wgt",
          "female", "age", "educ", "inc_q", "emp_in", "urbanicity", "regionwb",
          "con1", "con9", "internet_use",
          "fin46",
          "fin32", "fin33", "fin37", "fin42", "fh2", "fh2a",
          "fin24a", "fin24c", "fin45", "fin22b", "fin17c")

d <- df90[, keep]
dim(d)

# "Don't know" and "Refused" -> NA, identified from each variable's value labels
for (v in names(d)) {
  labs <- attr(d[[v]], "labels")
  dk   <- labs[names(labs) %in% c("Don't know", "Refused")]
  d[[v]][d[[v]] %in% dk] <- NA
}

round(colMeans(is.na(d)), 3)
sum(complete.cases(d))

# Phone ownership and type (con9 was asked only of phone owners)
d$phone <- NA
d$phone[which(d$con1 == 2)]                 <- "No phone"
d$phone[which(d$con1 == 1 & d$con9 == 2)]   <- "Basic phone"
d$phone[which(d$con1 == 1 & d$con9 == 1)]   <- "Smartphone"

# Wage income and employer type (fin33 was asked only of wage earners)
d$wage <- NA
d$wage[which(d$fin32 == 2)]                 <- "No wage"
d$wage[which(d$fin32 == 1 & d$fin33 == 2)]  <- "Private wage"
d$wage[which(d$fin32 == 1 & d$fin33 == 1)]  <- "Public wage"

d <- d[, !(names(d) %in% c("con1", "con9", "fin32", "fin33"))]

# Readable variable names
names(d)[names(d) == "fin46"]  <- "id"              # owns an identity document
names(d)[names(d) == "fin37"]  <- "gov_support"     # received financial support from government
names(d)[names(d) == "fin42"]  <- "agri_payment"    # received an agricultural payment
names(d)[names(d) == "fh2"]    <- "dom_remit"       # received a domestic remittance
names(d)[names(d) == "fh2a"]   <- "intl_remit"      # received an international remittance
names(d)[names(d) == "fin24a"] <- "emergency_funds" # difficulty of raising emergency funds in 30 days
names(d)[names(d) == "fin24c"] <- "disaster"        # experienced a natural disaster or severe weather
names(d)[names(d) == "fin45"]  <- "main_worry"      # greatest financial worry
names(d)[names(d) == "fin22b"] <- "borrow_family"   # borrowed from family or friends
names(d)[names(d) == "fin17c"] <- "savings_club"    # saved in a savings club or with a person outside the family
names(d)[names(d) == "emp_in"] <- "workforce"       # in the workforce
names(d)[names(d) == "inc_q"]  <- "income_q"        # within-economy household income quintile
names(d)[names(d) == "educ"]   <- "education"       # education level
names(d)[names(d) == "urbanicity"] <- "rural"       # rural or urban residence
names(d)[names(d) == "regionwb"]   <- "region"      # World Bank region

# Categorical predictors: survey labels as levels; remaining NA -> "Missing".
# Missingness is mostly by design (e.g. ID not asked in 11 economies); deleting incomplete
# rows would remove about 27% of respondents and 12 economies.
cat_vars <- c("female", "education", "income_q", "workforce", "rural", "region",
              "internet_use", "phone", "id",
              "wage", "gov_support", "agri_payment", "dom_remit", "intl_remit",
              "emergency_funds", "disaster", "main_worry", "borrow_family", "savings_club")

for (v in cat_vars) {
  x <- as.character(as_factor(d[[v]]))
  x[is.na(x)] <- "Missing"
  d[[v]] <- factor(x)
}

d$age      <- as.numeric(d$age)
d$economy  <- as.character(d$economy)
d$wgt      <- as.numeric(d$wgt)
d$unbanked <- as.numeric(d$unbanked)

dim(d)
sum(is.na(d))
summary(d)

saveRDS(d, "Data/Processed/findex_clean.rds")

# Script 1 - features and train/validation/test split ----
# Output: Data/Processed/findex_split.rds, Output/Figures/fig1, fig2

d <- readRDS("Data/Processed/findex_clean.rds")
dim(d)

# Baselines chosen for interpretation; predictions are unaffected
yes_no <- c("id", "gov_support", "agri_payment", "dom_remit", "intl_remit",
            "disaster", "borrow_family", "savings_club")
for (v in yes_no) {
  d[[v]] <- relevel(d[[v]], ref = "No")
}

d$female          <- relevel(d$female,          ref = "Male")
d$internet_use    <- relevel(d$internet_use,    ref = "No/DK/Ref")
d$workforce       <- relevel(d$workforce,       ref = "In the workforce")
d$rural           <- relevel(d$rural,           ref = "Urban")
d$education       <- relevel(d$education,       ref = "Secondary education")
d$income_q        <- relevel(d$income_q,        ref = "5")            # richest quintile
d$phone           <- relevel(d$phone,           ref = "Smartphone")
d$wage            <- relevel(d$wage,            ref = "No wage")
d$emergency_funds <- relevel(d$emergency_funds, ref = "Not difficult at all")
d$region          <- relevel(d$region,          ref = "Sub-Saharan Africa (excluding high income)")
d$main_worry      <- relevel(d$main_worry,      ref = "For monthly expenses, such as food, housing, or bills")

# Each feature uses only the respondent's own values, so no information crosses the split.
# age_sq: life-cycle pattern in account ownership (needed by the linear models)
d$age_sq <- d$age^2

# female_poor: women in income quintiles 1-2 (gender and income gaps may reinforce each other)
d$female_poor <- as.numeric(d$female == "Female" & d$income_q %in% c("1", "2"))

# digital_access: smartphone and internet use (digital accounts need both)
d$digital_access <- as.numeric(d$phone == "Smartphone" & d$internet_use == "Yes")

mean(d$female_poor)
mean(d$digital_access)

# Stratified by economy x unbanked status (Kohavi, 1995), so every economy has the same share
# of its respondents in each set. Respondents, not economies, are split (within-country
# targeting); performance in unseen economies is checked in Script 8 (Roberts et al., 2017).
set.seed(20261121)

d$stratum <- paste(d$economy, d$unbanked)
d$split   <- NA

for (s in unique(d$stratum)) {
  idx     <- which(d$stratum == s)
  idx     <- sample(idx)
  n       <- length(idx)
  n_train <- round(0.6 * n)
  n_val   <- round(0.2 * n)
  d$split[idx[1:n_train]]                         <- "train"
  d$split[idx[(n_train + 1):(n_train + n_val)]]   <- "validation"
  d$split[idx[(n_train + n_val + 1):n]]           <- "test"
}

d$stratum <- NULL

table(d$split)
round(tapply(d$unbanked, d$split, mean), 3)
tapply(d$economy, d$split, function(x) length(unique(x)))

saveRDS(d, "Data/Processed/findex_split.rds")

# Report Figure 1 (a and b): target variable
cb <- data.frame(status = factor(c("Has an account", "Unbanked"),
                                 levels = c("Has an account", "Unbanked")),
                 n = c(sum(d$unbanked == 0), sum(d$unbanked == 1)))
cb$share <- cb$n / sum(cb$n)

fig1 <- ggplot(cb, aes(x = status, y = n, fill = status)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = paste0(comma(n), "\n(", percent(share, accuracy = 0.1), ")")),
            vjust = -0.3, size = 4) +
  scale_fill_manual(values = c("Has an account" = col_lightblue, "Unbanked" = col_orange), guide = "none") +
  scale_y_continuous(labels = comma, expand = expansion(mult = c(0, 0.2))) +
  labs(title = "Class balance of the dependent variable",
       subtitle = "91,901 adults in 90 economies (Findex 2025, unweighted)",
       x = NULL, y = "Number of respondents") +
  theme_report
save_fig(fig1, "fig1_class_balance.png", width = 6, height = 5)

reg <- aggregate(unbanked ~ region, data = d, FUN = mean)
reg$region <- gsub(" \\(excluding high income\\)", "", as.character(reg$region))
overall <- mean(d$unbanked)

fig2 <- ggplot(reg, aes(x = reorder(region, unbanked), y = unbanked)) +
  geom_col(fill = col_blue, width = 0.65) +
  geom_text(aes(label = percent(unbanked, accuracy = 1)), hjust = 1.2, size = 3.8,
            colour = "white", fontface = "bold") +
  geom_hline(yintercept = overall, linetype = "dashed", colour = "grey40") +
  annotate("text", x = 0.6, y = overall, hjust = -0.05, size = 3.3, colour = "grey30",
           label = paste0("All 90 economies: ", percent(overall, accuracy = 0.1))) +
  coord_flip() +
  scale_y_continuous(labels = percent, limits = c(0, max(reg$unbanked) * 1.2), expand = c(0, 0)) +
  labs(title = "Share of adults without an account, by region",
       subtitle = "Analysis sample, unweighted; regions exclude their high-income economies",
       x = NULL, y = "Unbanked share") +
  theme_report +
  theme(panel.grid.major.y = element_blank())
save_fig(fig2, "fig2_unbanked_by_region.png")

# Script 2 - logistic regression and penalised logistic regression ----
# Fitted on the training set and compared on the validation set.
# Output: Output/Models/models_glm.rds, Output/Figures/fig4, fig5

d <- readRDS("Data/Processed/findex_split.rds")

# 20 survey predictors and 3 engineered features
f <- unbanked ~ female + age + age_sq + education + income_q + workforce + rural + region +
  internet_use + phone + digital_access + id +
  wage + gov_support + agri_payment + dom_remit + intl_remit +
  emergency_funds + disaster + main_worry + borrow_family + savings_club +
  female_poor

train <- d[d$split == "train", ]
val   <- d[d$split == "validation", ]

nrow(train)
nrow(val)

# Probability that a random unbanked respondent is ranked above a random banked one
# (rank / Mann-Whitney formula)
auc <- function(y, p) {
  r  <- rank(p)
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

logit <- glm(f, data = train, family = binomial)

# Coefficients on the log-odds scale, relative to the reference categories
round(summary(logit)$coefficients, 3)

p_val_logit <- predict(logit, newdata = val, type = "response")

auc_logit <- auc(val$unbanked, p_val_logit)
auc_logit

# model.matrix() uses only category names, so building it on the full data leaks nothing
x_all   <- model.matrix(f, data = d)[, -1]
x_train <- x_all[d$split == "train", ]
x_val   <- x_all[d$split == "validation", ]
y_train <- train$unbanked

ncol(x_train)

# Same 5 folds for every alpha
set.seed(20261121)
foldid <- sample(rep(1:5, length.out = nrow(x_train)))

# alpha: 0 = Ridge, 0.25-0.75 = Elastic Net, 1 = LASSO; lambda chosen by 5-fold CV AUC.
# glmnet standardises the predictors internally, on the training folds only.
alphas  <- c(0, 0.25, 0.5, 0.75, 1)
cv_fits <- list()
cv_auc  <- c()

for (a in alphas) {
  fit <- cv.glmnet(x_train, y_train, family = "binomial", alpha = a,
                   foldid = foldid, type.measure = "auc")
  cv_fits[[as.character(a)]] <- fit
  cv_auc[as.character(a)]    <- max(fit$cvm)
}

round(cv_auc, 4)

best_alpha <- as.numeric(names(cv_auc)[which.max(cv_auc)])
best_glmnet <- cv_fits[[as.character(best_alpha)]]
best_alpha
best_glmnet$lambda.min

coefs <- as.matrix(coef(best_glmnet, s = "lambda.min"))
coefs <- data.frame(variable = rownames(coefs), coef = round(coefs[, 1], 3))
coefs <- coefs[coefs$variable != "(Intercept)", ]

sum(coefs$coef != 0)
nrow(coefs)
head(coefs[order(-abs(coefs$coef)), ], 15)

p_val_glmnet <- as.numeric(predict(best_glmnet, newx = x_val, s = "lambda.min", type = "response"))
auc_glmnet   <- auc(val$unbanked, p_val_glmnet)
auc_glmnet

data.frame(model = c("Logistic regression", paste0("Penalised logit (alpha = ", best_alpha, ")")),
           validation_auc = round(c(auc_logit, auc_glmnet), 4))

saveRDS(list(logit = logit, glmnet = best_glmnet, best_alpha = best_alpha,
             p_val_logit = p_val_logit, p_val_glmnet = p_val_glmnet),
        "Output/Models/models_glm.rds")

# Report Figure 7 (a and b): pure LASSO on the training set, same folds as above.
# lambda.min: highest CV AUC; lambda.1se: simplest model within one standard error of the best
f <- unbanked ~ female + age + age_sq + education + income_q + workforce + rural + region +
  internet_use + phone + digital_access + id +
  wage + gov_support + agri_payment + dom_remit + intl_remit +
  emergency_funds + disaster + main_worry + borrow_family + savings_club +
  female_poor

x_all   <- model.matrix(f, data = d)[, -1]
x_train <- x_all[d$split == "train", ]
x_val   <- x_all[d$split == "validation", ]
y_train <- d$unbanked[d$split == "train"]
y_val   <- d$unbanked[d$split == "validation"]

set.seed(20261121)
foldid <- sample(rep(1:5, length.out = nrow(x_train)))
lasso_cv <- cv.glmnet(x_train, y_train, family = "binomial", alpha = 1,
                      foldid = foldid, type.measure = "auc")

cv_df <- data.frame(log_lambda = log(lasso_cv$lambda), auc = lasso_cv$cvm,
                    lo = lasso_cv$cvlo, hi = lasso_cv$cvup, nvars = lasso_cv$nzero)

n_min <- lasso_cv$nzero[lasso_cv$lambda == lasso_cv$lambda.min]
n_1se <- lasso_cv$nzero[lasso_cv$lambda == lasso_cv$lambda.1se]

n_min
n_1se

auc <- function(y, p) {
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
round(c(lambda_min = auc(y_val, as.numeric(predict(lasso_cv, newx = x_val, s = "lambda.min"))),
        lambda_1se = auc(y_val, as.numeric(predict(lasso_cv, newx = x_val, s = "lambda.1se")))), 4)

fig4 <- ggplot(cv_df, aes(x = nvars, y = auc)) +
  geom_line(colour = col_blue, linewidth = 1) +
  geom_point(colour = col_blue, size = 1.8) +
  geom_point(data = cv_df[cv_df$log_lambda == log(lasso_cv$lambda.min), ],
             colour = col_orange, size = 4) +
  geom_point(data = cv_df[cv_df$log_lambda == log(lasso_cv$lambda.1se), ],
             colour = col_aqua, size = 4) +
  annotate("text", x = n_min, y = max(cv_df$auc), vjust = -1, size = 3.3,
           label = "Best AUC", colour = "grey20") +
  annotate("text", x = n_1se, y = cv_df$auc[cv_df$log_lambda == log(lasso_cv$lambda.1se)],
           vjust = 2, size = 3.3, label = "One-SE rule", colour = "grey20") +
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.1))) +
  labs(title = "How many regressors are needed?",
       subtitle = "Cross-validated AUC of the LASSO against the number of regressors kept",
       x = "Number of regressors (non-zero coefficients)", y = "Cross-validated AUC") +
  theme_report
save_fig(fig4, "fig4_lasso_nvars.png")

cf <- as.matrix(coef(lasso_cv, s = "lambda.1se"))
cf <- data.frame(term = rownames(cf), coef = cf[, 1])
cf <- cf[cf$term != "(Intercept)" & cf$coef != 0, ]
cf$label <- nice_names(cf$term)
cf$direction <- ifelse(cf$coef > 0, "Higher chance of being unbanked", "Lower chance of being unbanked")

fig5 <- ggplot(cf, aes(x = reorder(label, coef), y = coef, fill = direction)) +
  geom_col(width = 0.7) +
  geom_hline(yintercept = 0, colour = "grey40") +
  coord_flip() +
  scale_fill_manual(values = c("Higher chance of being unbanked" = col_red,
                               "Lower chance of being unbanked" = col_blue), name = NULL) +
  labs(title = paste0("Regressors kept by the LASSO (one-SE rule): ", nrow(cf), " of ", ncol(x_train)),
       subtitle = "Coefficients on the log-odds scale, relative to each variable's reference category",
       x = NULL, y = "LASSO coefficient (log-odds)") +
  theme_report +
  theme(panel.grid.major.y = element_blank(), axis.text.y = element_text(size = 9))
save_fig(fig5, "fig5_lasso_coefs.png", width = 9, height = max(5, 0.25 * nrow(cf) + 2))

# Script 3 - decision tree and random forest ----
# Tuning by cross-validation in the training set (tree) or on the validation set (forest).
# Output: Output/Models/models_trees.rds, Output/Figures/tree.png, fig9

d <- readRDS("Data/Processed/findex_split.rds")
d$unbanked_f <- factor(d$unbanked, levels = c(0, 1))

train <- d[d$split == "train", ]
val   <- d[d$split == "validation", ]

# Same 23 predictors as Script 2
f_tree <- unbanked_f ~ female + age + age_sq + education + income_q + workforce + rural + region +
  internet_use + phone + digital_access + id +
  wage + gov_support + agri_payment + dom_remit + intl_remit +
  emergency_funds + disaster + main_worry + borrow_family + savings_club +
  female_poor

auc <- function(y, p) {
  r  <- rank(p)
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Large tree (small cp) with 10-fold CV, then pruned to the lowest cross-validated error
set.seed(20261121)
tree_big <- rpart(f_tree, data = train, method = "class",
                  control = rpart.control(cp = 0.0005, xval = 10, minbucket = 50))

cp_table <- tree_big$cptable
best_cp  <- cp_table[which.min(cp_table[, "xerror"]), "CP"]
tree     <- prune(tree_big, cp = best_cp)

best_cp
sum(tree$frame$var == "<leaf>")

p_val_tree <- predict(tree, newdata = val, type = "prob")[, "1"]
auc_tree   <- auc(val$unbanked, p_val_tree)
auc_tree

# Depth-3 tree, for display only
tree_show <- rpart(f_tree, data = train, method = "class",
                   control = rpart.control(cp = 0.0005, maxdepth = 3, minbucket = 50))

png("Output/Figures/tree.png", width = 1600, height = 1000, res = 150)
rpart.plot(tree_show, type = 2, extra = 104, under = TRUE, box.palette = "BuRd",
           main = "Decision tree (depth 3): probability of being unbanked")
dev.off()

# Grid: mtry (predictors tried at each split) x min.node.size; chosen by validation AUC
grid <- expand.grid(mtry = c(3, 5, 8), min.node.size = c(10, 50))
grid$val_auc <- NA

for (i in 1:nrow(grid)) {
  rf_i <- ranger(f_tree, data = train, num.trees = 500,
                 mtry = grid$mtry[i], min.node.size = grid$min.node.size[i],
                 probability = TRUE, respect.unordered.factors = "order",
                 seed = 20261121)
  p_i <- predict(rf_i, data = val)$predictions[, "1"]
  grid$val_auc[i] <- auc(val$unbanked, p_i)
}

grid$val_auc <- round(grid$val_auc, 4)
grid

best <- grid[which.max(grid$val_auc), ]
best

# Final forest, with permutation importance
rf <- ranger(f_tree, data = train, num.trees = 500,
             mtry = best$mtry, min.node.size = best$min.node.size,
             probability = TRUE, respect.unordered.factors = "order",
             importance = "permutation", seed = 20261121)

p_val_rf <- predict(rf, data = val)$predictions[, "1"]
auc_rf   <- auc(val$unbanked, p_val_rf)
auc_rf

imp <- sort(rf$variable.importance, decreasing = TRUE)
round(imp, 4)

glm_models <- readRDS("Output/Models/models_glm.rds")

comparison <- data.frame(
  model = c("Logistic regression", "Penalised logit (Elastic Net)", "Decision tree", "Random forest"),
  validation_auc = round(c(auc(val$unbanked, glm_models$p_val_logit),
                           auc(val$unbanked, glm_models$p_val_glmnet),
                           auc_tree, auc_rf), 4)
)
comparison

saveRDS(list(tree = tree, rf = rf, rf_grid = grid, best_cp = best_cp,
             p_val_tree = p_val_tree, p_val_rf = p_val_rf),
        "Output/Models/models_trees.rds")

# Report Figure 3: random forest variable importance
imp <- rf$variable.importance
imp_df <- data.frame(variable = names(imp), importance = as.numeric(imp))

group_of <- c(female = "Demographics", age = "Demographics", age_sq = "Demographics",
              education = "Demographics", income_q = "Demographics", workforce = "Demographics",
              rural = "Demographics", region = "Demographics", female_poor = "Demographics",
              internet_use = "Phone and internet", phone = "Phone and internet",
              digital_access = "Phone and internet",
              id = "Identity",
              wage = "Income sources", gov_support = "Income sources", agri_payment = "Income sources",
              dom_remit = "Income sources", intl_remit = "Income sources",
              emergency_funds = "Vulnerability", disaster = "Vulnerability", main_worry = "Vulnerability",
              borrow_family = "Vulnerability", savings_club = "Vulnerability")
imp_df$group <- factor(group_of[imp_df$variable],
                       levels = c("Demographics", "Phone and internet", "Identity", "Income sources", "Vulnerability"))

# * marks the variables used by the demographic targeting rules
pretty <- c(region = "Region", wage = "Wage income", education = "Education", phone = "Phone ownership",
            internet_use = "Internet use", age_sq = "Age squared", gov_support = "Government support",
            age = "Age", dom_remit = "Domestic remittances", id = "ID ownership",
            digital_access = "Smartphone + internet", workforce = "In workforce",
            emergency_funds = "Emergency funds", income_q = "Income quintile", savings_club = "Savings club",
            main_worry = "Main financial worry", female = "Female", agri_payment = "Agricultural payment",
            intl_remit = "International remittances", rural = "Rural", female_poor = "Poor woman",
            borrow_family = "Borrowed from family", disaster = "Natural disaster")
targeting_vars <- c("female", "income_q", "rural", "age", "female_poor")
imp_df$label <- ifelse(imp_df$variable %in% targeting_vars,
                       paste0(pretty[imp_df$variable], " *"), pretty[imp_df$variable])

fig9 <- ggplot(imp_df, aes(x = reorder(label, importance), y = importance, fill = group)) +
  geom_col(width = 0.75) +
  coord_flip() +
  scale_fill_manual(values = c("Demographics" = col_blue, "Phone and internet" = col_orange,
                               "Identity" = col_aqua, "Income sources" = col_yellow,
                               "Vulnerability" = col_magenta), name = NULL) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.08))) +
  labs(title = "Which characteristics help the random forest find the unbanked?",
       subtitle = "Permutation importance (mean decrease in accuracy). * = used in demographic targeting rules",
       x = NULL, y = "Permutation importance") +
  theme_report +
  theme(panel.grid.major.y = element_blank()) +
  guides(fill = guide_legend(nrow = 2))
save_fig(fig9, "fig9_rf_importance.png", width = 8, height = 7)

# Script 4 - cutoffs (validation) and final evaluation (test) ----
# Cutoffs and the final model are chosen on validation and frozen; the test set is used once.
# Output: Output/Tables/test_metrics.csv, Output/Models/test_predictions.rds, Output/Figures/fig6, fig7

d <- readRDS("Data/Processed/findex_split.rds")
d$unbanked_f <- factor(d$unbanked, levels = c(0, 1))

glm_models  <- readRDS("Output/Models/models_glm.rds")
tree_models <- readRDS("Output/Models/models_trees.rds")

val  <- d[d$split == "validation", ]
test <- d[d$split == "test", ]

f <- unbanked ~ female + age + age_sq + education + income_q + workforce + rural + region +
  internet_use + phone + digital_access + id +
  wage + gov_support + agri_payment + dom_remit + intl_remit +
  emergency_funds + disaster + main_worry + borrow_family + savings_club +
  female_poor

x_all  <- model.matrix(f, data = d)[, -1]
x_test <- x_all[d$split == "test", ]

auc <- function(y, p) {
  r  <- rank(p)
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Metrics at a cutoff (probability >= cutoff -> predicted unbanked)
class_metrics <- function(y, p, cutoff) {
  pred <- as.numeric(p >= cutoff)
  tp <- sum(pred == 1 & y == 1)
  tn <- sum(pred == 0 & y == 0)
  fp <- sum(pred == 1 & y == 0)
  fn <- sum(pred == 0 & y == 1)
  recall      <- tp / (tp + fn)
  specificity <- tn / (tn + fp)
  c(accuracy          = (tp + tn) / length(y),
    recall            = recall,
    specificity       = specificity,
    precision         = tp / (tp + fp),
    balanced_accuracy = (recall + specificity) / 2)
}

# Cutoff that maximises balanced accuracy (0.05 to 0.95)
best_cutoff <- function(y, p) {
  cuts <- seq(0.05, 0.95, by = 0.01)
  ba   <- sapply(cuts, function(k) class_metrics(y, p, k)["balanced_accuracy"])
  cuts[which.max(ba)]
}

p_val <- list(
  "Logistic regression"            = glm_models$p_val_logit,
  "Penalised logit (Elastic Net)"  = glm_models$p_val_glmnet,
  "Decision tree"                  = tree_models$p_val_tree,
  "Random forest"                  = tree_models$p_val_rf
)

val_results <- data.frame()
cutoffs     <- c()

for (m in names(p_val)) {
  k <- best_cutoff(val$unbanked, p_val[[m]])
  cutoffs[m] <- k
  val_results <- rbind(val_results,
                       data.frame(model = m,
                                  auc = auc(val$unbanked, p_val[[m]]),
                                  cutoff = k,
                                  t(class_metrics(val$unbanked, p_val[[m]], k))))
}

val_results[, -1] <- round(val_results[, -1], 4)
val_results

# Final model: highest validation AUC
final_model <- val_results$model[which.max(val_results$auc)]
final_model

p_test <- list(
  "Logistic regression"            = predict(glm_models$logit, newdata = test, type = "response"),
  "Penalised logit (Elastic Net)"  = as.numeric(predict(glm_models$glmnet, newx = x_test,
                                                        s = "lambda.min", type = "response")),
  "Decision tree"                  = predict(tree_models$tree, newdata = test, type = "prob")[, "1"],
  "Random forest"                  = predict(tree_models$rf, data = test)$predictions[, "1"]
)

# No-information benchmark: predict "has an account" for everyone
no_info_accuracy <- mean(test$unbanked == 0)
round(no_info_accuracy, 4)

test_results <- data.frame()
for (m in names(p_test)) {
  test_results <- rbind(test_results,
                        data.frame(model = m,
                                   auc = auc(test$unbanked, p_test[[m]]),
                                   cutoff = cutoffs[m],
                                   t(class_metrics(test$unbanked, p_test[[m]], cutoffs[m]))))
}
test_results[, -1] <- round(test_results[, -1], 4)
rownames(test_results) <- NULL
test_results

# Confusion matrix of the final model (rows = predicted, columns = actual; 1 = unbanked)
pred_final <- as.numeric(p_test[[final_model]] >= cutoffs[final_model])
table(Predicted = pred_final, Actual = test$unbanked)

write.csv(test_results, "Output/Tables/test_metrics.csv", row.names = FALSE)

test_out <- test[, c("economy", "wgt", "unbanked", "female", "age", "income_q", "rural",
                     "education", "region")]
test_out$p_logit  <- p_test[["Logistic regression"]]
test_out$p_glmnet <- p_test[["Penalised logit (Elastic Net)"]]
test_out$p_tree   <- p_test[["Decision tree"]]
test_out$p_rf     <- p_test[["Random forest"]]

saveRDS(list(test = test_out, cutoffs = cutoffs, final_model = final_model),
        "Output/Models/test_predictions.rds")

# Report Figure 2 (a and b): confusion matrix and ROC curves (test set)
preds        <- readRDS("Output/Models/test_predictions.rds")
test_metrics <- read.csv("Output/Tables/test_metrics.csv")

tst <- preds$test
cut <- preds$cutoffs[preds$final_model]
pred_class <- as.numeric(tst$p_rf >= cut)

cm <- as.data.frame(table(Predicted = pred_class, Actual = tst$unbanked))
cm$Predicted <- factor(cm$Predicted, levels = c(0, 1), labels = c("Predicted: has an account", "Predicted: unbanked"))
cm$Actual    <- factor(cm$Actual,    levels = c(0, 1), labels = c("Actually has an account", "Actually unbanked"))
cm$share     <- cm$Freq / ave(cm$Freq, cm$Actual, FUN = sum)

cm$meaning <- NA
cm$meaning[cm$Predicted == "Predicted: unbanked"       & cm$Actual == "Actually unbanked"]       <- "Unbanked found\n(true positive)"
cm$meaning[cm$Predicted == "Predicted: has an account" & cm$Actual == "Actually unbanked"]       <- "Unbanked missed\n= exclusion error (false negative)"
cm$meaning[cm$Predicted == "Predicted: unbanked"       & cm$Actual == "Actually has an account"] <- "Banked but selected\n= wasted budget (false positive)"
cm$meaning[cm$Predicted == "Predicted: has an account" & cm$Actual == "Actually has an account"] <- "Banked, correctly left out\n(true negative)"
cm$correct <- ifelse(grepl("true", cm$meaning), "Correct", "Error")

fig6 <- ggplot(cm, aes(x = Actual, y = Predicted, fill = correct)) +
  geom_tile(colour = "white", linewidth = 2) +
  geom_text(aes(label = paste0(meaning, "\n\n", comma(Freq), "  (", percent(share, accuracy = 0.1),
                               " of ", tolower(sub("Actually ", "", Actual)), ")")),
            size = 3.6, colour = "#191919", lineheight = 0.95) +
  scale_fill_manual(values = c("Correct" = col_lightblue, "Error" = "#f9b38f"), name = NULL) +
  scale_y_discrete(limits = rev) +
  labs(title = "Confusion matrix of the final model (random forest), test set",
       subtitle = paste0("Cutoff ", cut, " chosen on validation. Recall ",
                         percent(test_metrics$recall[test_metrics$model == "Random forest"], 0.1),
                         ", specificity ",
                         percent(test_metrics$specificity[test_metrics$model == "Random forest"], 0.1),
                         ", n = ", comma(nrow(tst))),
       x = NULL, y = NULL) +
  theme_report +
  theme(panel.grid = element_blank(), axis.text = element_text(size = 11, colour = "grey20"))
save_fig(fig6, "fig6_confusion_matrix.png", width = 8.5, height = 5.5)

roc_points <- function(y, p) {
  o <- order(-p); y <- y[o]
  data.frame(fpr = c(0, cumsum(y == 0) / sum(y == 0)),
             tpr = c(0, cumsum(y == 1) / sum(y == 1)))
}
score_cols <- c("Random forest" = "p_rf", "Logistic regression" = "p_logit",
                "Penalised logit (Elastic Net)" = "p_glmnet", "Decision tree" = "p_tree")

roc_df <- do.call(rbind, lapply(names(score_cols), function(m) {
  r <- roc_points(tst$unbanked, tst[[score_cols[m]]])
  r$model <- paste0(m, " (AUC ", sprintf("%.3f", test_metrics$auc[test_metrics$model == m]), ")")
  r
}))
roc_levels  <- unique(roc_df$model)
roc_df$model <- factor(roc_df$model, levels = roc_levels)
roc_colours <- setNames(model_cols[names(score_cols)], roc_levels)

fig7 <- ggplot(roc_df, aes(x = fpr, y = tpr, colour = model, linetype = model)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dotted", colour = "grey60") +
  geom_line(linewidth = 1) +
  scale_colour_manual(values = roc_colours, name = NULL) +
  scale_linetype_manual(values = setNames(c("solid", "solid", "dashed", "solid"), roc_levels), name = NULL) +
  coord_equal() +
  labs(title = "ROC curves on the test set",
       subtitle = "Logistic and penalised logit overlap almost exactly; dotted line = random guessing",
       x = "False positive rate (1 - specificity)", y = "True positive rate (recall)") +
  theme_report +
  guides(colour = guide_legend(ncol = 2))
save_fig(fig7, "fig7_roc.png", width = 7.5, height = 7.5)

# Script 5 - targeting: demographic rules versus model ----
# Test set only. In each economy the model selects as many respondents as each rule.
# Output: Output/Tables/targeting_results.csv, Output/Tables/fairness_results.csv,
#         Output/Figures/fig10_targeting_curve.png

preds <- readRDS("Output/Models/test_predictions.rds")
tst   <- preds$test
y     <- tst$unbanked
econ  <- tst$economy

nrow(tst)
sum(y)
length(unique(econ))

# Random tie-breaker for equal scores
set.seed(20261121)
tie <- runif(nrow(tst))

# Respondents with a missing income quintile or area are not selected by those rules
poor <- tst$income_q %in% c("1", "2")

rules <- list(
  "Women"              = tst$female == "Female",
  "Poorest 40%"        = poor,
  "Rural adults"       = tst$rural == "Rural",
  "Young adults 15-24" = tst$age <= 24,
  "Poor women"         = tst$female == "Female" & poor,
  "Poor rural adults"  = tst$rural == "Rural" & poor
)

# The k highest-scored respondents in each economy
select_within <- function(score, k_by_econ) {
  sel <- rep(FALSE, length(score))
  for (e in names(k_by_econ)) {
    k <- k_by_econ[[e]]
    if (k > 0) {
      idx <- which(econ == e)
      idx <- idx[order(-score[idx], tie[idx])]
      sel[idx[1:k]] <- TRUE
    }
  }
  sel
}

# share_targeted: programme size; unbanked_reached: 1 - exclusion error;
# already_banked: inclusion error (share of selected who already have an account)
target_stats <- function(sel) {
  c(share_targeted   = mean(sel),
    unbanked_reached = sum(sel & y == 1) / sum(y == 1),
    already_banked   = mean(y[sel] == 0))
}

results <- data.frame()
selections <- list()

for (r in names(rules)) {
  rule_sel  <- rules[[r]]
  k_by_econ <- tapply(rule_sel, econ, sum)
  rf_sel    <- select_within(tst$p_rf,    k_by_econ)
  lg_sel    <- select_within(tst$p_logit, k_by_econ)

  s_rule <- target_stats(rule_sel)
  s_rf   <- target_stats(rf_sel)
  s_lg   <- target_stats(lg_sel)

  results <- rbind(results, data.frame(
    rule                    = r,
    share_targeted          = s_rule["share_targeted"],
    reached_rule            = s_rule["unbanked_reached"],
    reached_random_forest   = s_rf["unbanked_reached"],
    reached_logit           = s_lg["unbanked_reached"],
    gain_rf_points          = 100 * (s_rf["unbanked_reached"] - s_rule["unbanked_reached"]),
    already_banked_rule     = s_rule["already_banked"],
    already_banked_rf       = s_rf["already_banked"]
  ))
  selections[[r]] <- list(rule = rule_sel, rf = rf_sel)
}

rownames(results) <- NULL
results[, -1] <- round(results[, -1], 3)
results

write.csv(results, "Output/Tables/targeting_results.csv", row.names = FALSE)

is_woman <- tst$female == "Female"
is_rural <- tst$rural == "Rural"

fair_stats <- function(sel) {
  c(women_share            = mean(is_woman[sel]),
    rural_share            = mean(is_rural[sel]),
    poor_share             = mean(poor[sel]),
    unbanked_women_reached = sum(sel & is_woman & y == 1) / sum(is_woman & y == 1))
}

fairness <- data.frame()
for (r in names(selections)) {
  fairness <- rbind(fairness,
                    data.frame(rule = r, selection = "Rule", t(fair_stats(selections[[r]]$rule))),
                    data.frame(rule = r, selection = "Random forest (same size)", t(fair_stats(selections[[r]]$rf))))
}
fairness[, 3:6] <- round(fairness[, 3:6], 3)

# Reference shares: all test respondents and the unbanked
round(c(women_all = mean(is_woman), women_among_unbanked = mean(is_woman[y == 1]),
        rural_all = mean(is_rural), rural_among_unbanked = mean(is_rural[y == 1]),
        poor_all  = mean(poor),     poor_among_unbanked  = mean(poor[y == 1])), 3)

fairness

write.csv(fairness, "Output/Tables/fairness_results.csv", row.names = FALSE)

# Each economy selects its highest-scored 0%, 2%, ..., 100% of respondents
n_by_econ <- tapply(rep(1, nrow(tst)), econ, sum)
budgets   <- seq(0, 1, by = 0.02)

curve <- data.frame()
for (b in budgets) {
  k <- round(b * n_by_econ)
  curve <- rbind(curve,
                 data.frame(budget = b, model = "Random forest",
                            reached = target_stats(select_within(tst$p_rf, k))["unbanked_reached"]),
                 data.frame(budget = b, model = "Logistic regression",
                            reached = target_stats(select_within(tst$p_logit, k))["unbanked_reached"]))
}
curve$reached[curve$budget == 0] <- 0

rule_points <- data.frame(rule = results$rule, budget = results$share_targeted, reached = results$reached_rule)
rule_points$lab_x <- c(0.66, 0.50, 0.74, 0.36, 0.30, 0.42)
rule_points$lab_y <- c(0.50, 0.34, 0.58, 0.18, 0.12, 0.24)

fig10 <- ggplot() +
  geom_abline(slope = 1, intercept = 0, linetype = "dotted", colour = "grey60") +
  geom_line(data = curve, aes(x = budget, y = reached, colour = model), linewidth = 1) +
  geom_segment(data = rule_points, aes(x = budget, y = reached, xend = lab_x, yend = lab_y),
               colour = "grey60", linewidth = 0.3) +
  geom_point(data = rule_points, aes(x = budget, y = reached), size = 3.5, colour = "#191919") +
  geom_text(data = rule_points, aes(x = lab_x, y = lab_y, label = rule),
            hjust = -0.05, size = 3.2, colour = "#191919") +
  annotate("text", x = 0.88, y = 0.84, label = "Random selection", angle = 45, size = 3, colour = "grey50") +
  scale_colour_manual(values = c("Random forest" = "#257de0", "Logistic regression" = "#f47230"), name = NULL) +
  scale_x_continuous(labels = percent, limits = c(0, 1)) +
  scale_y_continuous(labels = percent, limits = c(0, 1)) +
  coord_equal() +
  labs(title = "Targeting the unbanked: demographic rules versus model-based targeting",
       subtitle = "Test set. Curves: model selects the highest-scored share of adults within each economy.\nDots: demographic rules. A dot below a curve reaches fewer unbanked adults at the same cost.",
       x = "Share of adults targeted (programme size)", y = "Share of unbanked adults reached") +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), plot.title = element_text(face = "bold"),
        plot.title.position = "plot", plot.subtitle = element_text(colour = "grey30"),
        legend.position = "bottom")
ggsave("Output/Figures/fig10_targeting_curve.png", fig10, width = 8, height = 8.5, dpi = 300, bg = "white")

# Script 6 - hybrid targeting ----
# The programme keeps its target group, but its budget covers 25%, 50% or 75% of it.
# Compared: random selection within the group, model ranking within the group (hybrid), and
# the model without an eligibility rule. Test set; selection within each economy.
# Output: Output/Tables/hybrid_results.csv, Output/Figures/fig12_hybrid.png

preds <- readRDS("Output/Models/test_predictions.rds")
tst   <- preds$test
y     <- tst$unbanked
econ  <- tst$economy

# tie: tie-breaker as in Script 5; rand: score for random selection
set.seed(20261121)
tie  <- runif(nrow(tst))
rand <- runif(nrow(tst))

poor <- tst$income_q %in% c("1", "2")

rules <- list(
  "Women"              = tst$female == "Female",
  "Poorest 40%"        = poor,
  "Rural adults"       = tst$rural == "Rural",
  "Young adults 15-24" = tst$age <= 24,
  "Poor women"         = tst$female == "Female" & poor,
  "Poor rural adults"  = tst$rural == "Rural" & poor
)

# The k highest-scored eligible respondents in each economy
select_within <- function(score, k_by_econ, eligible = rep(TRUE, length(score))) {
  sel <- rep(FALSE, length(score))
  for (e in names(k_by_econ)) {
    k <- k_by_econ[[e]]
    if (k > 0) {
      idx <- which(econ == e & eligible)
      idx <- idx[order(-score[idx], tie[idx])]
      sel[idx[1:k]] <- TRUE
    }
  }
  sel
}

# reached: share of all unbanked selected; group_reached: share of the group's unbanked
# selected; already_banked: share of selected who already have an account
target_stats <- function(sel, group) {
  c(reached        = sum(sel & y == 1) / sum(y == 1),
    group_reached  = sum(sel & group & y == 1) / sum(group & y == 1),
    already_banked = mean(y[sel] == 0))
}

budget_shares <- c(0.25, 0.50, 0.75)
results <- data.frame()

for (r in names(rules)) {
  group   <- rules[[r]]
  n_group <- tapply(group, econ, sum)

  for (b in budget_shares) {
    k <- round(b * n_group)

    s_random <- target_stats(select_within(rand,      k, eligible = group), group)
    s_hybrid <- target_stats(select_within(tst$p_rf,  k, eligible = group), group)
    s_model  <- target_stats(select_within(tst$p_rf,  k), group)

    results <- rbind(results, data.frame(
      rule                 = r,
      budget_share_group   = b,
      reached_random       = s_random["reached"],
      reached_hybrid       = s_hybrid["reached"],
      reached_model        = s_model["reached"],
      group_reached_random = s_random["group_reached"],
      group_reached_hybrid = s_hybrid["group_reached"],
      group_reached_model  = s_model["group_reached"],
      banked_random        = s_random["already_banked"],
      banked_hybrid        = s_hybrid["already_banked"],
      banked_model         = s_model["already_banked"]
    ))
  }
}

rownames(results) <- NULL
results[, 3:11] <- round(results[, 3:11], 3)

results[, c("rule", "budget_share_group", "reached_random", "reached_hybrid", "reached_model")]
results[, c("rule", "budget_share_group", "group_reached_random", "group_reached_hybrid", "group_reached_model")]
results[, c("rule", "budget_share_group", "banked_random", "banked_hybrid", "banked_model")]

write.csv(results, "Output/Tables/hybrid_results.csv", row.names = FALSE)

h <- results[results$budget_share_group == 0.50, ]
methods  <- c("Random within the group", "Hybrid: rule + model ranking", "Model, no eligibility rule")
measures <- c("All unbanked adults reached", "Unbanked adults in the target group reached")

plot_df <- data.frame(
  rule    = rep(h$rule, times = 6),
  measure = rep(measures, each = 3 * nrow(h)),
  method  = rep(rep(methods, each = nrow(h)), times = 2),
  value   = c(h$reached_random, h$reached_hybrid, h$reached_model,
              h$group_reached_random, h$group_reached_hybrid, h$group_reached_model)
)
plot_df$rule    <- factor(plot_df$rule, levels = rev(names(rules)))
plot_df$method  <- factor(plot_df$method, levels = methods)
plot_df$measure <- factor(plot_df$measure, levels = measures)

fig12 <- ggplot(plot_df, aes(x = rule, y = value, fill = method)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.75) +
  geom_text(aes(label = percent(value, accuracy = 1)), position = position_dodge(width = 0.8),
            hjust = -0.15, size = 2.8, colour = "grey20") +
  coord_flip() +
  facet_wrap(~ measure) +
  scale_fill_manual(values = c("Random within the group"      = "#b5b5b5",
                               "Hybrid: rule + model ranking" = "#00b894",
                               "Model, no eligibility rule"   = "#257de0"), name = NULL) +
  scale_y_continuous(labels = percent, limits = c(0, 1.12), breaks = c(0, 0.25, 0.5, 0.75, 1),
                     expand = c(0, 0)) +
  labs(title = "Hybrid targeting: keep the eligibility rule, let the model choose within it",
       subtitle = "Test set; budget = 50% of the target group in each economy; all three methods select the same number of adults",
       x = NULL, y = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(),
        plot.title = element_text(face = "bold"), plot.title.position = "plot",
        plot.subtitle = element_text(colour = "grey30"), legend.position = "bottom",
        strip.text = element_text(face = "bold", size = 11)) +
  guides(fill = guide_legend(reverse = TRUE))
ggsave("Output/Figures/fig12_hybrid.png", fig12, width = 11, height = 6, dpi = 300, bg = "white")

# Script 7 - robustness: all 140 economies, ten common variables ----
# The 90 main economies keep their original split, so their test set is the same as in Scripts 4-5.
# Output: Output/Tables/robustness_auc.csv, robustness_targeting_90.csv, robustness_targeting_50.csv

df    <- read_dta(data_file)
d90   <- readRDS("Data/Processed/findex_split.rds")
preds <- readRDS("Output/Models/test_predictions.rds")

# Full-questionnaire economies, as in Script 0
miss_fin32 <- tapply(is.na(df$fin32), df$economy, mean)
full_econ  <- names(miss_fin32)[miss_fin32 < 0.99]
length(full_econ)

num <- function(x) as.numeric(x)

# Survey codes -> labelled factor; any other code (don't know, refused, not asked) -> "Missing"
code_factor <- function(x, codes, labels, ref) {
  x   <- num(x)
  out <- rep("Missing", length(x))
  for (i in seq_along(codes)) out[!is.na(x) & x == codes[i]] <- labels[i]
  droplevels(factor(out, levels = c(ref, setdiff(labels, ref), "Missing")))
}

e <- data.frame(economy  = as.character(df$economy),
                full_q   = as.character(df$economy) %in% full_econ,
                unbanked = 1 - num(df$account),
                age      = num(df$age))
e$age_sq       <- e$age^2
e$female       <- code_factor(df$female, c(1, 2), c("Female", "Male"), ref = "Male")
e$education    <- code_factor(df$educ, c(1, 2, 3), c("Primary or less", "Secondary", "Tertiary"), ref = "Secondary")
e$income_q     <- code_factor(df$inc_q, 1:5, as.character(1:5), ref = "5")
e$workforce    <- code_factor(df$emp_in, c(1, 2), c("In workforce", "Out of workforce"), ref = "In workforce")
e$rural        <- code_factor(df$urbanicity, c(1, 2), c("Rural", "Urban"), ref = "Urban")
e$phone_own    <- code_factor(df$con1, c(1, 2), c("Yes", "No"), ref = "Yes")
e$internet_use <- code_factor(df$internet_use, c(1, 0), c("Yes", "No"), ref = "No")
e$id           <- code_factor(df$fin46, c(1, 2), c("Yes", "No"), ref = "No")
e$region       <- factor(as.character(as_factor(df$regionwb)))
e$region       <- relevel(e$region, ref = grep("Sub-Saharan", levels(e$region), value = TRUE)[1])

dim(e)
length(unique(e$economy))
colSums(is.na(e))

e$split <- NA

# 90 main economies: original split, after checking that the rows are the same people in the same order
idx90 <- which(e$full_q)
same_people <- identical(e$economy[idx90], as.character(d90$economy)) &&
  all(e$unbanked[idx90] == d90$unbanked) &&
  isTRUE(all.equal(e$age[idx90], as.numeric(d90$age)))
same_people
if (!same_people) stop("Rows do not match findex_split.rds - do not continue; report this output.")
e$split[idx90] <- as.character(d90$split)

# 50 short-questionnaire economies: stratified 60/20/20 split as in Script 1
set.seed(20261121)
idx50   <- which(!e$full_q)
stratum <- paste(e$economy[idx50], e$unbanked[idx50])
for (s in unique(stratum)) {
  rows <- idx50[stratum == s]
  rows <- rows[sample.int(length(rows))]
  n    <- length(rows)
  n_tr <- round(0.6 * n)
  n_va <- round(0.2 * n)
  e$split[rows[seq_len(n_tr)]]        <- "train"
  e$split[rows[n_tr + seq_len(n_va)]] <- "validation"
  e$split[rows[-seq_len(n_tr + n_va)]] <- "test"
}

table(e$split, ifelse(e$full_q, "90 full", "50 short"))
round(tapply(e$unbanked, list(e$split, ifelse(e$full_q, "90 full", "50 short")), mean), 3)

f <- unbanked ~ female + age + age_sq + education + income_q + workforce + rural + region +
  phone_own + internet_use + id
f_rf <- update(f, y_f ~ .)

e$y_f <- factor(e$unbanked)
train <- e[e$split == "train", ]
val   <- e[e$split == "validation", ]
test  <- e[e$split == "test", ]

auc <- function(y, p) {
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

logit <- glm(f, data = train, family = binomial)

# Random forest: mtry chosen on validation AUC; node size 50 and 500 trees as in Script 3
val_auc_rf <- c()
for (m in c(2, 3, 5)) {
  fit <- ranger(f_rf, data = train, num.trees = 500, mtry = m, min.node.size = 50,
                probability = TRUE, seed = 20261121)
  val_auc_rf[as.character(m)] <- auc(val$unbanked, predict(fit, val)$predictions[, "1"])
}
round(val_auc_rf, 4)
best_mtry <- as.numeric(names(which.max(val_auc_rf)))
rf <- ranger(f_rf, data = train, num.trees = 500, mtry = best_mtry, min.node.size = 50,
             probability = TRUE, seed = 20261121)

round(auc(val$unbanked, predict(logit, val, type = "response")), 4)

test$p_basic_rf    <- predict(rf, test)$predictions[, "1"]
test$p_basic_logit <- predict(logit, test, type = "response")

t90 <- test[test$full_q, ]
t50 <- test[!test$full_q, ]

# Same people as in Script 4
identical(t90$economy, as.character(preds$test$economy)) && all(t90$unbanked == preds$test$unbanked)
t90$p_main_rf <- preds$test$p_rf

auc_table <- data.frame(
  sample = c("All 140 economies", "90 full-questionnaire", "50 short-questionnaire", "90 full-questionnaire"),
  model  = c("Basic RF (10 variables)", "Basic RF (10 variables)", "Basic RF (10 variables)", "Main RF (23 variables)"),
  n      = c(nrow(test), nrow(t90), nrow(t50), nrow(t90)),
  unbanked_share = round(c(mean(test$unbanked), mean(t90$unbanked), mean(t50$unbanked), mean(t90$unbanked)), 3),
  auc_rf    = round(c(auc(test$unbanked, test$p_basic_rf), auc(t90$unbanked, t90$p_basic_rf),
                      auc(t50$unbanked, t50$p_basic_rf), auc(t90$unbanked, t90$p_main_rf)), 4),
  auc_logit = round(c(auc(test$unbanked, test$p_basic_logit), auc(t90$unbanked, t90$p_basic_logit),
                      auc(t50$unbanked, t50$p_basic_logit), NA), 4)
)
auc_table

# Same selection as in Script 5
select_within <- function(score, econ, tie, k_by_econ) {
  sel <- rep(FALSE, length(score))
  for (g in names(k_by_econ)) {
    k <- k_by_econ[[g]]
    if (k > 0) {
      idx <- which(econ == g)
      idx <- idx[order(-score[idx], tie[idx])]
      sel[idx[1:k]] <- TRUE
    }
  }
  sel
}

compare_rules <- function(dd, scores) {
  set.seed(20261121)
  tie  <- runif(nrow(dd))
  y    <- dd$unbanked
  econ <- dd$economy
  poor <- dd$income_q %in% c("1", "2")
  rules <- list("Women"              = dd$female == "Female",
                "Poorest 40%"        = poor,
                "Rural adults"       = dd$rural == "Rural",
                "Young adults 15-24" = dd$age <= 24,
                "Poor women"         = dd$female == "Female" & poor,
                "Poor rural adults"  = dd$rural == "Rural" & poor)
  out <- data.frame()
  for (r in names(rules)) {
    rule_sel <- rules[[r]]
    k   <- tapply(rule_sel, econ, sum)
    row <- data.frame(rule = r, share_targeted = mean(rule_sel),
                      reached_rule = sum(rule_sel & y == 1) / sum(y == 1))
    for (s in names(scores)) {
      sel <- select_within(scores[[s]], econ, tie, k)
      row[[paste0("reached_", s)]] <- sum(sel & y == 1) / sum(y == 1)
    }
    out <- rbind(out, row)
  }
  out[, -1] <- round(out[, -1], 3)
  out
}

targ90 <- compare_rules(t90, list(main_rf = t90$p_main_rf, basic_rf = t90$p_basic_rf,
                                  basic_logit = t90$p_basic_logit))
targ90

targ50 <- compare_rules(t50, list(basic_rf = t50$p_basic_rf, basic_logit = t50$p_basic_logit))
targ50

write.csv(auc_table, "Output/Tables/robustness_auc.csv", row.names = FALSE)
write.csv(targ90, "Output/Tables/robustness_targeting_90.csv", row.names = FALSE)
write.csv(targ50, "Output/Tables/robustness_targeting_50.csv", row.names = FALSE)

# Script 8 - robustness: leave-countries-out ----
# The 90 economies are split into 5 groups; each group is predicted by models fitted on the
# other four. Evaluated on the original test respondents.
# Output: Output/Tables/lco_auc.csv, Output/Tables/lco_targeting.csv, Output/Models/lco_predictions.rds

d     <- readRDS("Data/Processed/findex_split.rds")
preds <- readRDS("Output/Models/test_predictions.rds")
d$economy <- as.character(d$economy)
d$y_f     <- factor(d$unbanked)

f <- unbanked ~ female + age + age_sq + education + income_q + workforce + rural + region +
  internet_use + phone + digital_access + id +
  wage + gov_support + agri_payment + dom_remit + intl_remit +
  emergency_funds + disaster + main_worry + borrow_family + savings_club +
  female_poor
f_rf <- update(f, y_f ~ .)

# Random order within region, so each region is spread across the groups
set.seed(20261121)
econ_info <- unique(d[, c("economy", "region")])
econ_info <- econ_info[order(econ_info$region, runif(nrow(econ_info))), ]
econ_info$fold <- rep(1:5, length.out = nrow(econ_info))
d$fold <- econ_info$fold[match(d$economy, econ_info$economy)]

table(econ_info$fold)
table(d$fold)
table(econ_info$region, econ_info$fold)

# Dummy columns built once from category names. A category absent from the training economies
# gets a logit coefficient of 0 (all missing income quintiles are in Lesotho).
X <- model.matrix(f, data = d)

sort(table(d$economy[d$income_q == "Missing"]), decreasing = TRUE)[1:5]

d$p_lco_rf    <- NA
d$p_lco_logit <- NA

for (k in 1:5) {
  fit_rows  <- d$fold != k
  pred_rows <- d$fold == k

  rf <- ranger(f_rf, data = d[fit_rows, ], num.trees = 500, mtry = 5, min.node.size = 50,
               probability = TRUE, seed = 20261121)
  d$p_lco_rf[pred_rows] <- predict(rf, d[pred_rows, ])$predictions[, "1"]

  lg <- glm.fit(x = X[fit_rows, ], y = d$unbanked[fit_rows], family = binomial())
  b  <- lg$coefficients
  b[is.na(b)] <- 0
  d$p_lco_logit[pred_rows] <- plogis(as.vector(X[pred_rows, ] %*% b))

  cat("Fold", k, "done\n")
}

saveRDS(d[, c("economy", "unbanked", "split", "fold", "p_lco_rf", "p_lco_logit")],
        "Output/Models/lco_predictions.rds")

auc <- function(y, p) {
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

tst <- d[d$split == "test", ]

# Same people as in Script 4
identical(tst$economy, as.character(preds$test$economy)) && all(tst$unbanked == preds$test$unbanked)
tst$p_within_rf <- preds$test$p_rf

auc_table <- data.frame(
  model = c("Random forest, within-country (main)", "Random forest, out-of-country",
            "Logistic regression, out-of-country", "Random forest, out-of-country (all 91,901 respondents)"),
  auc = round(c(auc(tst$unbanked, tst$p_within_rf), auc(tst$unbanked, tst$p_lco_rf),
                auc(tst$unbanked, tst$p_lco_logit), auc(d$unbanked, d$p_lco_rf)), 4)
)
auc_table

# Out-of-country AUC within each held-out group
round(sapply(1:5, function(k) auc(d$unbanked[d$fold == k], d$p_lco_rf[d$fold == k])), 4)

# select_within() and compare_rules() from Script 7
lco_targ <- compare_rules(tst, list(within_rf = tst$p_within_rf, lco_rf = tst$p_lco_rf,
                                    lco_logit = tst$p_lco_logit))
lco_targ

write.csv(auc_table, "Output/Tables/lco_auc.csv", row.names = FALSE)
write.csv(lco_targ, "Output/Tables/lco_targeting.csv", row.names = FALSE)

# Session information ----
sessionInfo()
