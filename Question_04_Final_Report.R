# ==============================================================================
# 4. Can a developer’s network characteristics and network structure help
#    predict whether they are a web or machine learning developer?
# ==============================================================================
# Plan:
# 1) Construct data where each node is an observation and each
# predictor is derived from network characteristics such as degree,
# clustering coefficient, betweenness, pagerank and 
# eigenvector centrality.
# Construct spectral embedding coordinates derived from singular
# value decomposition.
# 2) Fit a classification model (regularized lasso logistic regression) to 
# predict whether the node is a web or ML developer and compare results.

# ------------------------------------------------------------------------------
# Load Required Libraries
# ------------------------------------------------------------------------------
library(tidyverse)
library(igraph)
library(Matrix)
library(rARPACK)   # Efficient computation of top eigenvalues for large sparse matrices
library(glmnet)    # Penalized logistic regression
library(caret)     # Data splitting and preprocessing
library(pROC)      # ROC Curve & ROC-AUC
library(PRROC)     # Precision-Recall Curve & PR-AUC
library(patchwork) # Combine plots

# ------------------------------------------------------------------------------
# Import Data & Build Network Graph ## CHANGE OR REMOVE THIS SECTION ##
# ------------------------------------------------------------------------------
file_path <- "/Users/liddleroche/Documents/TAMU/stat_636/github/" 
setwd(file_path)

temp_zip <- tempfile(fileext = ".zip")
download.file("https://snap.stanford.edu/data/git_web_ml.zip", temp_zip, mode = "wb")

temp_dir <- tempdir()
unzip(temp_zip, exdir = temp_dir)

edges_path  <- file.path(temp_dir, "git_web_ml/musae_git_edges.csv")
targets_path <- file.path(temp_dir, "git_web_ml/musae_git_target.csv")

edges <- read_csv(edges_path)
nodes <- read_csv(targets_path)

# Build undirected follower graph
g <- graph_from_data_frame(d = edges, directed = FALSE)
cat("Network built successfully: n =", vcount(g), "nodes, m =", ecount(g), "edges.\n")

# ------------------------------------------------------------------------------
# Spectral Analysis & Selecting Embedding Dimension "d" (Scree Plot)
# ------------------------------------------------------------------------------
cat("\n--- Spectral Gap Analysis ---\n")
A <- get.adjacency(g)

# Compute top 40 absolute eigenvalues using Lanczos iteration (rARPACK)
# top_evals <- abs(eigs(A, k = 40)$values)
top_evals <- sort(abs(eigs(A, k = 40, which = "LM")$values),decreasing = TRUE)

# Plot Scree Plot to inspect the spectral gap
plot(
  top_evals, 
  type = "b", 
  pch  = 19, 
  col  = "#4E79A7",
  xlab = "Dimension / Eigenvalue Index (k)",
  ylab = "Absolute Eigenvalue |lambda_k|",
  main = "Scree Plot of GitHub Network Adjacency Matrix",
  cex.lab = 1.3,
  cex.axis = 1.2,
  cex.main = 1.5
)
grid(col = "gray85", lty = "dotted")

# Add visual markers for candidate cutoffs
abline(v = c(3, 5, 10), col = c("#E15759", "#59A14F", "#4E79A7"), lty = 2, lwd = 2)
legend(
  "topright", 
  legend = c("d = 3", "d = 5", "d = 10"),
  col    = c("#E15759", "#59A14F", "#4E79A7"), 
  lty    = 2, 
  lwd    = 2, 
  bty    = "n",
  cex = 1.2
)

# Red line (x = 3)
text(x = 3, y = 140, labels = "d = 3, AUC = 0.748, PR-AUC = 0.498", 
     pos = 4, col = "#E15759", cex = 1.1, font = 2)

# Green line (x = 5)
text(x = 5, y = 130, labels = "d = 5, AUC = 0.819, PR-AUC = 0.610", 
     pos = 4, col = "#59A14F", cex = 1.1, font = 2)

# Blue line (x = 10)
text(x = 10, y = 120, labels = "d = 10, AUC = 0.833, PR-AUC = 0.633", 
     pos = 4, col = "#4E79A7", cex = 1.1, font = 2)

# COMMENT: Based on the scree plot d = 5 is a good choice for the embedding dimension that will
#          capture most of the structural variance.

# Automated Elbow Selection via Profile Likelihood (Zhu & Ghodsi Algorithm)
optimal_d <- dim_select(top_evals)
cat("Automated optimal embedding dimension (Zhu & Ghodsi): d =", optimal_d, "\n")

# Set chosen dimension for ASE (e.g., d = 5 or optimal_d)
d_chosen <- 5
cat("Selected embedding dimension for ASE: d =", d_chosen, "\n")

# ==============================================================================
# Feature Extraction (Centralities & Adjacency Spectral Embedding)
# ==============================================================================
cat("\n--- Extracting Network Features ---\n")

# Compute Topological Centralities
centrality_df <- tibble(
  id          = as.integer(V(g)$name),
  degree      = degree(g),
  pagerank    = page_rank(g)$vector,
  clustering  = transitivity(g, type = "local", isolates = "zero"),
  betweenness = betweenness(g, directed = FALSE, normalized = TRUE),
  eigenvector = eigen_centrality(g)$vector
)

# Compute d-dimensional Adjacency Spectral Embedding (ASE)
set.seed(42)
ase_res  <- embed_adjacency_matrix(g, no = d_chosen, weights = NA)
ase_df   <- as.data.frame(ase_res$X)
colnames(ase_df) <- paste0("ASE_Dim", 1:d_chosen)
ase_df$id <- as.integer(V(g)$name)

# Combine Centralities + ASE Coordinates with Target Labels
model_df <- nodes %>%
  mutate(id = row_number() - 1) %>%
  inner_join(centrality_df, by = "id") %>%
  inner_join(ase_df, by = "id")


# ==============================================================================
# MODEL A: Scalar Centralities Only (Degree, PageRank, Clustering, Betweenness, Eigenvector)
# ==============================================================================

# ------------------------------------------------------------------------------
# Data Preprocessing & Partitioning (Scalar Centralities Only)
# ------------------------------------------------------------------------------
y <- as.factor(model_df$ml_target)

# Extract predictor matrix X using ONLY scalar network centralities
X_cent_raw <- model_df %>%
  dplyr::select(degree, pagerank, clustering, betweenness, eigenvector) %>%
  as.matrix()

# Stratified 70/30 train/test split (same seed for direct comparison)
set.seed(42)
train_idx <- createDataPartition(y, p = 0.7, list = FALSE)

X_train_cent_raw <- X_cent_raw[train_idx, ]
y_train          <- y[train_idx]

X_test_cent_raw  <- X_cent_raw[-train_idx, ]
y_test           <- y[-train_idx]

# Standardize predictors using training parameters
preProcValues <- preProcess(X_train_cent_raw, method = c("center", "scale"))
X_train_cent  <- predict(preProcValues, X_train_cent_raw)
X_test_cent   <- predict(preProcValues, X_test_cent_raw)

# ------------------------------------------------------------------------------
# Model Fitting (Lasso Logistic Regression - Centralities Only)
# ------------------------------------------------------------------------------
cat("\n--- Fitting Regularized Model (Centralities Only) ---\n")

set.seed(42)
cv_lasso_cent <- cv.glmnet(
  x            = X_train_cent,
  y            = y_train,
  family       = "binomial",
  alpha        = 1,          # Lasso penalty for feature selection
  type.measure = "auc"        # Optimize ROC-AUC
)

cat("Optimal Lambda (min):", cv_lasso_cent$lambda.min, "\n")

# Display Lasso non-zero coefficients
cat("\nSelected Model Coefficients (Centralities Only):\n")
print(coef(cv_lasso_cent, s = "lambda.min"))

# ------------------------------------------------------------------------------
# Model Evaluation (ROC, Precision-Recall Curves & Thresholding)
# ------------------------------------------------------------------------------
cat("\n--- STEP 6: Model Evaluation (Centralities Only) ---\n")

# Predict test set probabilities
test_probs     <- predict(cv_lasso_cent, newx = X_test_cent, s = "lambda.min", type = "response")
test_probs_vec <- as.vector(test_probs)

# ------------------------------------------------------------------------------
# ROC Curve & ROC-AUC
# ------------------------------------------------------------------------------
roc_cent <- roc(y_test, test_probs_vec)
auc_cent <- auc(roc_cent)
cat("Test ROC-AUC (Centralities Only):", round(auc_cent, 4), "\n")

plot(
  roc_cent, 
  col  = "#E15759", 
  lwd  = 2, 
  main = paste0("Centralities Only: ROC Curve (AUC = ", round(auc_cent, 3), ")")
)
grid(col = "gray85", lty = "dotted")

# ------------------------------------------------------------------------------
# Precision-Recall Curve & PR-AUC
# ------------------------------------------------------------------------------
y_test_numeric <- as.numeric(as.character(y_test))

pr_cent <- pr.curve(
  scores.class0  = test_probs_vec, 
  weights.class0 = y_test_numeric, 
  curve          = TRUE
)

cat("Test PR-AUC (Centralities Only):", round(pr_cent$auc.integral, 4), "\n")

plot(
  pr_cent, 
  color = "#E15759", 
  main  = paste0("Centralities Only: PR Curve (AUC = ", round(pr_cent$auc.integral, 3), ")")
)

# ------------------------------------------------------------------------------
# Threshold Selection: Youden's J Criterion & Selected Cutoff (t = 0.30)
# ------------------------------------------------------------------------------

# Compute theoretical optimal threshold using Youden's J Statistic
youden_thresh <- coords(
  roc_cent, 
  x           = "best", 
  best.method = "youden", 
  ret         = c("threshold", "sensitivity", "specificity", "accuracy")
)

cat("\n--- Theoretical Optimal Threshold (Youden's J) ---\n")
print(round(youden_thresh, 4))

# Evaluate confusion matrix at selected decision threshold t = 0.30
t_selected <- 0.30
test_preds_30 <- factor(ifelse(test_probs_vec > t_selected, 1, 0), levels = c("0", "1"))

cm_30 <- confusionMatrix(test_preds_30, y_test, positive = "1")

cat("\n--- Confusion Matrix at Selected Threshold (t =", t_selected, ") ---\n")
print(cm_30$table)

cat("\nSummary Metrics (Centralities Only, t = 0.30):\n")
cat("Overall Accuracy: ", round(cm_30$overall["Accuracy"], 4), "\n")
cat("Balanced Accuracy:", round(cm_30$byClass["Balanced Accuracy"], 4), "\n")
cat("Sensitivity (ML): ", round(cm_30$byClass["Sensitivity"], 4), "\n")
cat("Specificity (Web):", round(cm_30$byClass["Specificity"], 4), "\n")

# ------------------------------------------------------------------------------
# Visualization: Lasso Feature Importance Bar Chart (Centralities Only)
# ------------------------------------------------------------------------------

# Extract coefficients from the cv_lasso_cent model
coef_matrix <- as.matrix(coef(cv_lasso_cent, s = "lambda.min"))

coef_df <- data.frame(
  Feature = rownames(coef_matrix),
  Coefficient = coef_matrix[, 1]
) %>%
  filter(Feature != "(Intercept)" & Coefficient != 0) %>%
  arrange(Coefficient)

ggplot(coef_df, aes(x = reorder(Feature, Coefficient), y = Coefficient, fill = Coefficient > 0)) +
  geom_bar(stat = "identity", width = 0.6) +
  geom_text(aes(label = sprintf("%.2f", Coefficient), hjust = ifelse(Coefficient > 0, -0.2, 1.2)), size = 4) +
  coord_flip() +
  # Updated to match the skyblue (Web) and orange (ML) color scheme from previous charts
  scale_fill_manual(values = c("#4E79A7", "#F28E2B"), labels = c("Predicts Web", "Predicts ML")) +
  scale_y_continuous(limits = c(-20, 20)) +
  labs(
    title = "Lasso Logistic Regression Coefficients",
    subtitle = "Model A: Network Centralities Only",
    x = "Network Predictor",
    y = "Log-Odds Coefficient (lambda.min)",
    fill = "Direction"
  ) +
  theme_minimal() +
  theme(axis.text.y = element_text(size = 12, face = "bold"))

# The plot shows the log-odds coefficients from the lasso logistic regression model.
# The results suggest pagerank is the strongest predictor of ml developers
# while degree is the strongest predictor of web developers with
# betweenness also being highly predictive of web developers.

# ==============================================================================
# MODEL B: 5D ASE Coordinates Only (ASE_Dim1 through ASE_Dim5)
# ==============================================================================

# ------------------------------------------------------------------------------
# Data Preprocessing & Partitioning (5D ASE Only)
# ------------------------------------------------------------------------------
y <- as.factor(model_df$ml_target)

# Extract predictor matrix X using ONLY 5D ASE spectral coordinates
X_ase_raw <- model_df %>%
  dplyr::select(starts_with("ASE_Dim")) %>%
  as.matrix()

# Stratified 70/30 train/test split (same seed for direct comparison)
set.seed(42)
train_idx <- createDataPartition(y, p = 0.7, list = FALSE)

X_train_ase_raw <- X_ase_raw[train_idx, ]
y_train         <- y[train_idx]

X_test_ase_raw  <- X_ase_raw[-train_idx, ]
y_test          <- y[-train_idx]

# Standardize predictors using training parameters (prevent data leakage)
preProcValues <- preProcess(X_train_ase_raw, method = c("center", "scale"))
X_train_ase   <- predict(preProcValues, X_train_ase_raw)
X_test_ase    <- predict(preProcValues, X_test_ase_raw)

# ------------------------------------------------------------------------------
# Model Fitting (Lasso Logistic Regression - 5D ASE Only)
# ------------------------------------------------------------------------------
cat("\n--- Fitting Regularized Model (5D ASE Only) ---\n")

set.seed(42)
cv_lasso_ase <- cv.glmnet(
  x            = X_train_ase,
  y            = y_train,
  family       = "binomial",
  alpha        = 1,          # Lasso penalty for feature selection
  type.measure = "auc"        # Optimize ROC-AUC
)

cat("Optimal Lambda (min):", cv_lasso_ase$lambda.min, "\n")

# Display Lasso non-zero coefficients
cat("\nSelected Model Coefficients (5D ASE Only):\n")
print(coef(cv_lasso_ase, s = "lambda.min"))

# ------------------------------------------------------------------------------
# Model Evaluation (ROC, Precision-Recall Curves & Thresholding)
# ------------------------------------------------------------------------------
cat("\n--- Model Evaluation (5D ASE Only) ---\n")

# Predict test set probabilities
test_probs     <- predict(cv_lasso_ase, newx = X_test_ase, s = "lambda.min", type = "response")
test_probs_vec <- as.vector(test_probs)

# ------------------------------------------------------------------------------
# ROC Curve & ROC-AUC
# ------------------------------------------------------------------------------
roc_ase <- roc(y_test, test_probs_vec)
auc_ase <- auc(roc_ase)
cat("Test ROC-AUC (5D ASE Only):", round(auc_ase, 4), "\n")

plot(
  roc_ase, 
  col  = "#B07AA1", 
  lwd  = 2, 
  main = paste0("5D ASE Only: ROC Curve (AUC = ", round(auc_ase, 3), ")")
)
grid(col = "gray85", lty = "dotted")

# ------------------------------------------------------------------------------
# Precision-Recall Curve & PR-AUC
# ------------------------------------------------------------------------------
y_test_numeric <- as.numeric(as.character(y_test))

pr_ase <- pr.curve(
  scores.class0  = test_probs_vec, 
  weights.class0 = y_test_numeric, 
  curve          = TRUE
)

cat("Test PR-AUC (5D ASE Only):", round(pr_ase$auc.integral, 4), "\n")

plot(
  pr_ase, 
  color = "#B07AA1", 
  main  = paste0("5D ASE Only: PR Curve (AUC = ", round(pr_ase$auc.integral, 3), ")")
)

# ------------------------------------------------------------------------------
# Threshold Selection: Youden's J Criterion & Selected Cutoff (t = 0.35)
# ------------------------------------------------------------------------------

# Compute theoretical optimal threshold using Youden's J Statistic
youden_thresh <- coords(
  roc_ase, 
  x           = "best", 
  best.method = "youden", 
  ret         = c("threshold", "sensitivity", "specificity", "accuracy")
)

cat("\n--- Theoretical Optimal Threshold (Youden's J) ---\n")
print(round(youden_thresh, 4))

# Evaluate confusion matrix at selected decision threshold t = 0.35
t_selected <- 0.35
test_preds_35 <- factor(ifelse(test_probs_vec > t_selected, 1, 0), levels = c("0", "1"))

cm_35 <- confusionMatrix(test_preds_35, y_test, positive = "1")

cat("\n--- Confusion Matrix at Selected Threshold (t =", t_selected, ") ---\n")
print(cm_35$table)

cat("\nSummary Metrics (5D ASE Only, t = 0.35):\n")
cat("Overall Accuracy: ", round(cm_35$overall["Accuracy"], 4), "\n")
cat("Balanced Accuracy:", round(cm_35$byClass["Balanced Accuracy"], 4), "\n")
cat("Sensitivity (ML): ", round(cm_35$byClass["Sensitivity"], 4), "\n")
cat("Specificity (Web):", round(cm_35$byClass["Specificity"], 4), "\n")

# ------------------------------------------------------------------------------
# Visualization: Lasso Feature Importance Bar Chart (5D ASE Only)
# ------------------------------------------------------------------------------
# Extract coefficients from the cv_lasso_ase model (Model B)
coef_matrix <- as.matrix(coef(cv_lasso_ase, s = "lambda.min"))

coef_df <- data.frame(
  Feature = rownames(coef_matrix),
  Coefficient = coef_matrix[, 1]
) %>%
  filter(Feature != "(Intercept)" & Coefficient != 0) %>%
  arrange(Coefficient)

ggplot(coef_df, aes(x = reorder(Feature, Coefficient), y = Coefficient, fill = Coefficient > 0)) +
  geom_bar(stat = "identity", width = 0.6) +
  geom_text(aes(label = sprintf("%.2f", Coefficient), hjust = ifelse(Coefficient > 0, -0.2, 1.2)), size = 4) +
  coord_flip() +
  # Using the hex codes from your snippet (can also be "skyblue", "orange")
  scale_fill_manual(values = c("#4E79A7", "#F28E2B"), labels = c("Predicts Web", "Predicts ML")) +
  scale_y_continuous(limits = c(-10, 10)) +
  labs(
    title = "Lasso Logistic Regression Coefficients",
    subtitle = "Model B: 5D ASE Coordinates Only",
    x = "Network Predictor",
    y = "Log-Odds Coefficient (lambda.min)",
    fill = "Direction"
  ) +
  theme_minimal() +
  theme(axis.text.y = element_text(size = 12, face = "bold"))

# ------------------------------------------------------------------------------
# Visualization 1: Latent Space Coordinates (ASE Dim 5 vs. Dim 4)
# ------------------------------------------------------------------------------
ase_plot_df_5v4 <- data.frame(
  ASE_Dim5 = model_df$ASE_Dim5,
  ASE_Dim4 = model_df$ASE_Dim4,
  Developer_Type = factor(model_df$ml_target, labels = c("Web (0)", "ML (1)"))
) %>%
  arrange(Developer_Type)

ggplot(ase_plot_df_5v4, aes(x = ASE_Dim5, y = ASE_Dim4, fill = Developer_Type)) +
  # shape 21 enables borders. color sets the border color, stroke sets the thickness
  geom_point(shape = 21, color = "black", stroke = 0.3, alpha = 0.6, size = 2.5) +
  scale_fill_manual(values = c("#4E79A7", "#F28E2B")) +
  labs(
    title = "Adjacency Spectral Embedding of GitHub Social Network",
    subtitle = "ASE Dimension 5 (Web) vs. Dimension 4 (ML)",
    x = "ASE Dimension 5 (Predicts Web)",
    y = "ASE Dimension 4 (Predicts ML)",
    fill = "Developer type" 
  ) +
  theme_minimal(base_size = 15)


# ------------------------------------------------------------------------------
# Visualization 2: Latent Space Coordinates (ASE Dim 1 vs. Dim 4)
# ------------------------------------------------------------------------------
ase_plot_df_1v4 <- data.frame(
  ASE_Dim1 = model_df$ASE_Dim1,
  ASE_Dim4 = model_df$ASE_Dim4,
  Developer_Type = factor(model_df$ml_target, labels = c("Web (0)", "ML (1)"))
) %>%
  arrange(Developer_Type)

ggplot(ase_plot_df_1v4, aes(x = ASE_Dim1, y = ASE_Dim4, fill = Developer_Type)) +
  geom_point(shape = 21, color = "black", stroke = 0.3, alpha = 0.6, size = 2.5) +
  scale_fill_manual(values = c("#4E79A7", "#F28E2B")) +
  labs(
    title = "Adjacency Spectral Embedding of GitHub Social Network",
    subtitle = "ASE Dimension 1 (Web) vs. Dimension 4 (ML)",
    x = "ASE Dimension 1 (Predicts Web)",
    y = "ASE Dimension 4 (Predicts ML)",
    fill = "Developer type" 
  ) +
  theme_minimal(base_size = 15)

# ==============================================================================
# MODEL C: Network Centralities + 5D ASE Coordinates
# ==============================================================================

# ------------------------------------------------------------------------------
# Feature Extraction (Centralities + Adjacency Spectral Embedding)
# ------------------------------------------------------------------------------
cat("\n--- Extracting Network Features ---\n")

# Compute Topological Centralities
centrality_df <- tibble(
  id          = as.integer(V(g)$name),
  degree      = degree(g),
  pagerank    = page_rank(g)$vector,
  clustering  = transitivity(g, type = "local", isolates = "zero"),
  betweenness = betweenness(g, directed = FALSE, normalized = TRUE),
  eigenvector = eigen_centrality(g)$vector
)

# Compute d-dimensional Adjacency Spectral Embedding (ASE)
set.seed(42)
ase_res  <- embed_adjacency_matrix(g, no = d_chosen, weights = NA)
ase_df   <- as.data.frame(ase_res$X)
colnames(ase_df) <- paste0("ASE_Dim", 1:d_chosen)
ase_df$id <- as.integer(V(g)$name)

# Combine Centralities + ASE Coordinates with Target Labels
model_df <- nodes %>%
  mutate(id = row_number() - 1) %>%
  inner_join(centrality_df, by = "id") %>%
  inner_join(ase_df, by = "id")

# ------------------------------------------------------------------------------
# Network Assortativity (Homophily)
# ------------------------------------------------------------------------------
# Match vertex names to model_df$id
target_vec <- model_df$ml_target[match(as.integer(V(g)$name), model_df$id)]

# Convert binary 0/1 target into clean 1-based integers (0 -> 1, 1 -> 2)
types_vec <- as.integer(target_vec) + 1L

# Compute nominal assortativity
r_assort <- assortativity_nominal(g, types = types_vec, directed = FALSE)
cat("\nNominal Assortativity Coefficient (r_a):", round(r_assort, 4), "\n")

# The network yields a nominal assortativity coefficient of 0.3778 suggesting
# strong assortative mixing - web developers prefer to connect to other web
# developers and ML developers prefer to connect to other ML developers.
# This strong homophilic structure provides the theoretical rationale for utilizing 
# spectral embedding coordinates and network centralities to predict developer type.

# ------------------------------------------------------------------------------
# Train / Test Partitioning & Standardization
# ------------------------------------------------------------------------------
cat("\n--- Data Partitioning & Preprocessing ---\n")

# Target variable y (binary factor)
y <- as.factor(model_df$ml_target)

# Predictor matrix X
X_raw <- model_df %>%
  dplyr::select(degree, pagerank, clustering, betweenness, eigenvector, starts_with("ASE_Dim")) %>%
  as.matrix()

# Stratified 70/30 Train/Test Split
set.seed(42)
train_idx <- createDataPartition(y, p = 0.7, list = FALSE)

X_train_raw <- X_raw[train_idx, ]
y_train     <- y[train_idx]

X_test_raw  <- X_raw[-train_idx, ]
y_test      <- y[-train_idx]

# Standardize predictors using training parameters (prevents data leakage)
preProcValues <- preProcess(X_train_raw, method = c("center", "scale"))
X_train       <- predict(preProcValues, X_train_raw)
X_test        <- predict(preProcValues, X_test_raw)

# ------------------------------------------------------------------------------
# Model Fitting (Lasso Logistic Regression)
# ------------------------------------------------------------------------------
cat("\n--- Fitting Regularized Model ---\n")

set.seed(42)
cv_lasso_q4 <- cv.glmnet(
  x            = X_train,
  y            = y_train,
  family       = "binomial",
  alpha        = 1,          # Lasso penalty
  type.measure = "auc"        # Optimize ROC-AUC
)

cat("Optimal Lambda (min):", cv_lasso_q4$lambda.min, "\n")

# Display Lasso non-zero coefficients
cat("\nSelected Model Coefficients:\n")
print(coef(cv_lasso_q4, s = "lambda.min"))

# ------------------------------------------------------------------------------
# Model Evaluation (Optimal Threshold, ROC, Precision-Recall Curves)
# ------------------------------------------------------------------------------
cat("\n--- Model Evaluation ---\n")

# Predict test set probabilities
test_probs     <- predict(cv_lasso_q4, newx = X_test, s = "lambda.min", type = "response")
test_probs_vec <- as.vector(test_probs)

# ------------------------------------------------------------------------------
# ROC Curve & ROC-AUC
# ------------------------------------------------------------------------------
roc_q4 <- roc(y_test, test_probs_vec)
auc_q4 <- auc(roc_q4)
cat("Test ROC-AUC:", round(auc_q4, 4), "\n")

plot(
  roc_q4, 
  col  = "#4E79A7", 
  lwd  = 2, 
  main = paste0("ROC Curve (AUC = ", round(auc_q4, 3), ")")
)
grid(col = "gray85", lty = "dotted")

# ------------------------------------------------------------------------------
# Precision-Recall Curve & PR-AUC
# ------------------------------------------------------------------------------
y_test_numeric <- as.numeric(as.character(y_test))

pr_q4 <- pr.curve(
  scores.class0 = as.vector(test_probs), 
  weights.class0 = y_test_numeric, 
  curve          = TRUE
)

cat("Test PR-AUC:", round(pr_q4$auc.integral, 4), "\n")

plot(
  pr_q4, 
  color = "#4E79A7", 
  main  = paste0("Precision-Recall Curve (PR-AUC = ", round(pr_q4$auc.integral, 3), ")")
)

# ------------------------------------------------------------------------------
# Threshold Selection: Youden's J Criterion vs. Manual Choice (t = 0.35)
# ------------------------------------------------------------------------------
# Compute mathematical optimal threshold using Youden's J Statistic
youden_thresh <- coords(roc_q4, x = "best", best.method = "youden", 
                        ret = c("threshold", "sensitivity", "specificity", "accuracy"))

cat("\n--- Theoretical Optimal Threshold (Youden's J) ---\n")
print(round(youden_thresh, 4))

# Set practical decision threshold at t = 0.35 (close to Youden's J, balancing sensitivity & specificity)
t_selected <- 0.35

# Convert probabilities to binary factor predictions
test_preds_35 <- factor(ifelse(test_probs_vec > t_selected, 1, 0), levels = c("0", "1"))

# Compute Confusion Matrix
cm_35 <- confusionMatrix(test_preds_35, y_test, positive = "1")

cat("\n--- Confusion Matrix & Performance at Selected Threshold (t =", t_selected, ") ---\n")
print(cm_35$table)

cat("\nSummary Metrics (t = 0.35):\n")
cat("Overall Accuracy: ", round(cm_35$overall["Accuracy"], 4), "\n")
cat("Balanced Accuracy:", round(cm_35$byClass["Balanced Accuracy"], 4), "\n")
cat("Sensitivity (ML): ", round(cm_35$byClass["Sensitivity"], 4), "\n")
cat("Specificity (Web):", round(cm_35$byClass["Specificity"], 4), "\n")

# Instead of using t = 0.50 for the cutoff to classify web/ml which restricts
# the sensitivity to 0.1893, we used t = 0.35 based on Youden's optimal J statistic.
# This accounts for the almost 3:1 web to ml ratio in which the sample mean is
# approximately 26% ml and 74% web developer. A regularized logistic regression
# tends to shrink the predicted probability toward the sample mean (i.e., 26%).
# As a result, both the sensitivity and specificity are about 75% meaning
# the lasso model correctly identifies 73.5% of the ml developers and 
# correctly identifies about 75.9% of web developers.

# ------------------------------------------------------------------------------
# Visualization: Latent Space Coordinates (ASE Dim 5 vs. Dim 4)
# ------------------------------------------------------------------------------
ase_plot_df <- data.frame(
  ASE_Dim5 = model_df$ASE_Dim5,
  ASE_Dim4 = model_df$ASE_Dim4,
  Developer_Type = factor(model_df$ml_target, labels = c("Web (0)", "ML (1)"))
) %>%
  arrange(Developer_Type)

ggplot(ase_plot_df, aes(x = ASE_Dim5, y = ASE_Dim4, fill = Developer_Type)) +
  # shape 21 enables borders. color sets the border color, stroke sets the thickness
  geom_point(shape = 21, color = "black", stroke = 0.3, alpha = 0.6, size = 2.5) +
  # Changed to scale_fill_manual
  scale_fill_manual(values = c("#4E79A7", "#F28E2B")) +
  labs(
    title = "Adjacency Spectral Embedding of GitHub Social Network",
    subtitle = "ASE Dimension 5 (Web) vs. Dimension 4 (ML)",
    x = "ASE Dimension 5 (Predicts Web)",
    y = "ASE Dimension 4 (Predicts ML)",
    fill = "Developer type" # Changed to fill
  ) +
  theme_minimal()

# Adjacency Spectral Embedding (ASE) takes the GitHub network and squashes it down
# into a flat coordinate-based map (latent space). To do so, it performs a 
# Singular Value Decomposition (SVD) on the network's adjacency matrix. As a result,
# nodes that are heavily connected to each other are placed closer together.

# The scatter plot shows the latent space of the Github network projecting the
# nodes onto ASE Dimension 5 which is the strongest predictor of web developers
# and ASE Dimension 4 which is the strongest predictor of ML developers.
# The plot shows ml developers (orange) are tightly clustered at the origin
# while web developers (blue) are spread out along dimension 5. Despite
# the two developer types clustered together rather than separated into two
# distinct clusters, this projection distinguishes ml developers whose 
# network behavior is tightly clustered compared to web developers whose 
# network behavior is broader and more spread out. 


# ------------------------------------------------------------------------------
# Visualization: Lasso Feature Importance Bar Chart (Centralities + ASE Dimensions)
# ------------------------------------------------------------------------------
coef_matrix <- as.matrix(coef(cv_lasso_q4, s = "lambda.min"))
coef_df <- data.frame(
  Feature = rownames(coef_matrix),
  Coefficient = coef_matrix[, 1]
) %>%
  filter(Feature != "(Intercept)" & Coefficient != 0) %>%
  arrange(Coefficient)

ggplot(coef_df, aes(x = reorder(Feature, Coefficient), y = Coefficient, fill = Coefficient > 0)) +
  geom_bar(stat = "identity", width = 0.6) +
  geom_text(aes(label = sprintf("%.2f", Coefficient), hjust = ifelse(Coefficient > 0, -0.2, 1.2)), size = 4) +
  coord_flip() +
  scale_fill_manual(values = c("#4E79A7", "#F28E2B"), labels = c("Predicts Web", "Predicts ML")) +
  scale_y_continuous(limits = c(-10, 10)) +
  labs(
    title = "Lasso Logistic Regression Coefficients",
    # subtitle = "Selected Network Predictors for Developer Type",
    subtitle = "Model C: Network Centralities + ASE Dimensions",
    x = "Network Predictor",
    y = "Log-Odds Coefficient (lambda.min)",
    fill = "Direction"
  ) +
  theme_minimal() +
  theme(axis.text.y = element_text(size = 12, face = "bold"))

# The plot shows the log-odds coefficients from the lasso logistic regression model.
# Lasso shrinks redundant or highly correlated features toward zero.
# ASE Dimension 1 was removed from the model, potentially because
# it shares explanatory information with the degree metrics.
# The results suggest pagerank is the strongest predictor of ml developers
# with the ASE_Dimension4 and ASE Dimension3 coming in a distant second and third,
# respectively. Conversely, degree is the strongest predictor of web developers with
# eigenvector centrality, ASE_Dimension5, and betweenness also being highly predictive 
# of web developers.

# ==============================================================================
# 3-WAY MODEL COMPARISON: ROC & PRECISION-RECALL CURVES (QUESTION 4)
# ==============================================================================
# Model 4A: Scalar Centralities Only (roc_cent, pr_cent)
# Model 4B: 5D ASE Coordinates Only  (roc_ase,  pr_ase)
# Model 4C: Centralities + 5D ASE     (roc_q4,   pr_q4)

# Set up a 2-panel layout (Side-by-Side: ROC on Left, PR on Right)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3.5, 1.5))

# ------------------------------------------------------------------------------
# Panel 1: Combined 3-Way ROC Curve Comparison
# ------------------------------------------------------------------------------
plot(
  roc_cent, 
  col  = "#E41A1C", # Red line: Centralities Only
  lwd  = 2, 
  main = "ROC Curve Comparison"
)

# Overlay 5D ASE Only curve (Dashed Purple line)
lines(
  roc_ase, 
  col  = "#984EA3", 
  lwd  = 2,
  lty  = 2
)

# Overlay Full Model curve (Solid Blue line)
lines(
  roc_q4, 
  col  = "#377EB8", 
  lwd  = 2
)

grid(col = "gray85", lty = "dotted")

legend(
  "bottomright",
  legend = c(
    paste0("Model A: Centralities Only (AUC = ", round(auc(roc_cent), 3), ")"),
    paste0("Model B: 5D ASE Only (AUC = ", round(auc(roc_ase), 3), ")"),
    paste0("Model C: Combined (AUC = ", round(auc(roc_q4), 3), ")")
  ),
  col    = c("#E41A1C", "#984EA3", "#377EB8"),
  lwd    = 2,
  lty    = c(1, 2, 1),
  bty    = "n",
  cex    = 0.85
)

# ------------------------------------------------------------------------------
# Panel 2: Combined 3-Way Precision-Recall (PR) Curve Comparison
# ------------------------------------------------------------------------------
plot(
  pr_cent$curve[, 1], pr_cent$curve[, 2],
  type = "l",
  col  = "#E41A1C",
  lwd  = 2,
  xlim = c(0, 1),
  ylim = c(0, 1),
  xlab = "Recall",
  ylab = "Precision",
  main = "Precision-Recall Curve Comparison"
)

# Overlay 5D ASE Only PR curve
lines(
  pr_ase$curve[, 1], pr_ase$curve[, 2],
  col  = "#984EA3",
  lwd  = 2,
  lty  = 2
)

# Overlay Full Model PR curve
lines(
  pr_q4$curve[, 1], pr_q4$curve[, 2],
  col  = "#377EB8",
  lwd  = 2
)

grid(col = "gray85", lty = "dotted")

legend(
  "bottomleft",
  legend = c(
    paste0("Model A: Centralities Only (PR-AUC = ", round(pr_cent$auc.integral, 3), ")"),
    paste0("Model B: 5D ASE Only (PR-AUC = ", round(pr_ase$auc.integral, 3), ")"),
    paste0("Model C: Combined (PR-AUC = ", round(pr_q4$auc.integral, 3), ")")
  ), # <-- Added closing parenthesis for c()
  col    = c("#E41A1C", "#984EA3", "#377EB8"),
  lwd    = 2,
  lty    = c(1, 2, 1),
  bty    = "n",
  cex    = 0.85
) 

# Reset graphics device back to single panel
par(mfrow = c(1, 1))

# ==============================================================================
# 3-WAY MODEL COMPARISON: LASSO COEFFICIENT BAR CHART
# ==============================================================================
# Model 4A: Scalar Centralities Only
# Model 4B: 5D ASE Coordinates Only
# Model 4C: Centralities + 5D ASE

# ------------------------------------------------------------------------------
# Helper: build a lasso coefficient bar chart from a cv.glmnet model
# ------------------------------------------------------------------------------
plot_lasso_coefs <- function(cv_model, subtitle, ylim = c(-10, 10)) {
  coef_matrix <- as.matrix(coef(cv_model, s = "lambda.min"))
  
  coef_df <- data.frame(
    Feature     = rownames(coef_matrix),
    Coefficient = coef_matrix[, 1]
  ) %>%
    filter(Feature != "(Intercept)" & Coefficient != 0) %>%
    mutate(Direction = ifelse(Coefficient > 0, "Predicts ML", "Predicts Web"))
  
  ggplot(coef_df, aes(x = reorder(Feature, Coefficient), y = Coefficient, fill = Direction)) +
    geom_bar(stat = "identity", width = 0.6) +
    geom_text(aes(label = sprintf("%.2f", Coefficient),
                  hjust = ifelse(Coefficient > 0, -0.2, 1.2)), size = 4) +
    coord_flip() +
    # Named values + drop = FALSE keep colors/legend consistent across panels,
    # even if a model only has positive or only negative coefficients
    scale_fill_manual(
      values = c("Predicts Web" = "#4E79A7", "Predicts ML" = "#F28E2B"),
      drop = FALSE
    ) +
    scale_y_continuous(limits = ylim) +
    labs(
      subtitle = subtitle,
      x = "Network Predictor",
      y = "Log-Odds Coefficient (lambda.min)",
      fill = "Direction"
    ) +
    theme_minimal() +
    # theme(axis.text.y = element_text(size = 12, face = "bold"))
    theme(
      plot.subtitle = element_text(face = "bold", size = 13),   # bold subtitles
      axis.text.y   = element_text(size = 12, face = "plain")   # feature names no longer bold
    )
}

# ------------------------------------------------------------------------------
# Build the three plots
# ------------------------------------------------------------------------------
p_a <- plot_lasso_coefs(cv_lasso_cent, "Model A: Network Centralities Only", ylim = c(-22, 22))
p_b <- plot_lasso_coefs(cv_lasso_ase,  "Model B: 5D ASE Coordinates Only", ylim = c(-10, 10))
p_c <- plot_lasso_coefs(cv_lasso_q4,   "Model C: Centralities + ASE Coordinates", ylim = c(-10, 10))

# ------------------------------------------------------------------------------
# Combine: 1 row x 3 columns, one shared legend and one shared title
# ------------------------------------------------------------------------------
combined <- (p_a | (p_b + labs(x = NULL)) | (p_c + labs(x = NULL))) +
  plot_layout(guides = "collect") +
  plot_annotation(
    title = "Lasso Logistic Regression Coefficients",
    # theme = theme(plot.title = element_text(size = 16, face = "bold", hjust = 0.5))
    theme = theme(plot.title = element_text(size = 16, face = "bold", hjust = 0.5))
  ) &
  theme(legend.position = "bottom")

combined

# Save at a wide aspect ratio so the three panels aren't cramped
ggsave("Q4LassoCoefficientsCombined.png", combined, width = 18, height = 6, dpi = 300)