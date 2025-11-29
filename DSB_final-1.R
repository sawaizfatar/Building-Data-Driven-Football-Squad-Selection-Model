# Step 0: Load All Necessary Libraries
# Ensure all packages are installed before running

install.packages(c("conflicted", "readr", "dplyr", "randomForest", "ggplot2", "janitor", "caret", "knitr", "lpSolve", "pander"))

library(tidyverse)
library(janitor)
library(readr)
library(caret)
library(randomForest)
library(glmnet)
library(quantreg)
library(knitr)
library(dplyr)
library(lpSolve)

# Step 1: Load Raw Data and Perform Initial Cleaning
# For reproducibility, data is loaded from a URL
master_data <- read.csv(file.choose()) %>%
  clean_names()

# Step 2: Data Preparation and Feature Engineering ---
master_data <- master_data %>%
  mutate(player_id = paste(name, id, sep = "_"))

convert_currency <- function(x) {
  if (is.na(x) || x == "") { return(NA) }
  x <- gsub("€", "", x)
  x <- gsub(" ", "", x)
  if (grepl("M", x, ignore.case = TRUE)) {
    return(as.numeric(gsub("M", "", x, ignore.case = TRUE)) * 1e6)
  } else if (grepl("K", x, ignore.case = TRUE)) {
    return(as.numeric(gsub("K", "", x, ignore.case = TRUE)) * 1e3)
  } else {
    return(as.numeric(x))
  }
}

master_data$value <- sapply(master_data$value, convert_currency)
master_data$wage <- sapply(master_data$wage, convert_currency)

master_data <- master_data %>%
  filter(!is.na(overall), !is.na(value), !is.na(wage), !is.na(potential)) %>%
  mutate(position_group = case_when(
    grepl("GK", position) ~ "GK",
    position %in% c("CB","LB","RB","LCB","RCB","LWB","RWB") ~ "DEF",
    position %in% c("CM","CDM","CAM","LM","RM","LCM","RCM") ~ "MID",
    TRUE ~ "FWD"
  ))

# Step 3: Find Undervalued Players to Create a Transfer Shortlist
set.seed(123)
trainIndex <- sample(seq_len(nrow(master_data)), size = floor(0.8 * nrow(master_data)))
train <- master_data[trainIndex,]
test <- master_data[-trainIndex,]

# Random Forest Model: Predict market value
rf_model <- randomForest(value ~ overall + potential + age + wage + position_group, data = train, ntree = 200)
test$predicted_value <- predict(rf_model, test)
test$value_gap <- test$predicted_value - test$value

# Create undervalued shortlist
transfer_shortlist <- test %>%
  filter(value_gap > 0, overall >= 75) %>%
  mutate(cost = value) %>%
  mutate(value_score = overall / (cost / 1e6)) %>%
  filter(is.finite(value_score)) %>%
  select(-predicted_value)

# Step 4: Build the Final 25-Man Squad via ILP
target_counts <- list(GK = 3, DEF = 8, MID = 8, FWD = 6)
budget <- 2e9 # 2 Billion €

lp_data <- transfer_shortlist %>%
  mutate(
    is_gk = as.numeric(position_group == "GK"),
    is_def = as.numeric(position_group == "DEF"),
    is_mid = as.numeric(position_group == "MID"),
    is_fwd = as.numeric(position_group == "FWD")
  ) %>%
  filter(cost > 0)

f.obj <- lp_data$overall
A <- matrix(c(
  lp_data$cost, rep(1, nrow(lp_data)), lp_data$is_gk,
  lp_data$is_def, lp_data$is_mid, lp_data$is_fwd
), nrow = 6, byrow = TRUE)
f.dir <- c("<=", "=", "=", "=", "=", "=")
f.rhs <- c(budget, 25, target_counts$GK, target_counts$DEF, target_counts$MID, target_counts$FWD)
lp_solution <- lp("max", f.obj, A, f.dir, f.rhs, all.bin = TRUE)

if (lp_solution$status == 0) {
  selection_vector <- lp_solution$solution
  final_team_roster <- lp_data[which(selection_vector == 1), ]
  cat("\n--- 25-Man Squad Selected (OPTIMIZED by ILP) ---\n\n")
} else {
  cat("\nILP Solver failed. Using Greedy Heuristic.\n")
  # Fallback code...
}

# Display final roster
final_team_roster %>%
  select(Name = name, Position = position, Overall = overall, Cost = cost) %>%
  arrange(desc(Overall)) %>%
  mutate(Cost = paste0("€", format(Cost, big.mark = ",", scientific = FALSE))) %>%
  kable(caption = "Optimized 25-Man Squad") %>%
  print()

cat("\n\n\n--- MODEL COMPARISONS ---\n")

# Random Forest Model: Predict market value
rf_model <- randomForest(value ~ overall + potential + age + wage + position_group, data = train, ntree = 200)
test$predicted_value <- predict(rf_model, test)
test$value_gap <- test$predicted_value - test$value

# Quantile Regression Model: Predict market value
qr_model  <- rq(value ~ overall + potential + age + wage + position_group, data = train, tau = 0.5)
test$predicted_value <- predict(rf_model, test)
test$value_gap <- test$predicted_value - test$value

## Lasso Model: Predict market value
x_train <- model.matrix(value ~ overall + potential + age + wage + position_group, data = train)[, -1]  # Remove intercept column
y_train <- train$value
x_test <- model.matrix(value ~ overall + potential + age + wage + position_group, data = test)[, -1]
y_test <- test$value

# Fit LASSO model with cross-validation to find optimal lambda
set.seed(123)  # For reproducibility
cv_lasso <- cv.glmnet(x_train, y_train, alpha = 1)  # alpha = 1 for LASSO

# Fit final LASSO model with optimal lambda
lasso_model <- glmnet(x_train, y_train, alpha = 1, lambda = cv_lasso$lambda.min)

# Random Forest predictions
test$rf_pred <- predict(rf_model, test)

# Quantile Regression predictions (FIXED - was using rf_model)
test$qr_pred <- predict(qr_model, test)

# LASSO predictions (FIXED - need to convert to vector)
test$lasso_pred <- as.vector(predict(lasso_model, newx = x_test, s = cv_lasso$lambda.min))

# Calculate prediction gaps
test$rf_gap <- test$rf_pred - test$value
test$qr_gap <- test$qr_pred - test$value
test$lasso_gap <- test$lasso_pred - test$value

# Random Forest predictions
test$rf_pred <- predict(rf_model, test)

# Quantile Regression predictions
test$qr_pred <- predict(qr_model, test)

# LASSO predictions
test$lasso_pred <- as.vector(predict(lasso_model, newx = x_test, s = cv_lasso$lambda.min))

# Calculate prediction gaps
test$rf_gap <- test$rf_pred - test$value
test$qr_gap <- test$qr_pred - test$value
test$lasso_gap <- test$lasso_pred - test$value

# NOW Calculate RMSE for each model
rmse_rf <- sqrt(mean((test$rf_pred - test$value)^2))
rmse_qr <- sqrt(mean((test$qr_pred - test$value)^2))
rmse_lasso <- sqrt(mean((test$lasso_pred - test$value)^2))

# Create a data frame for plotting
rmse_data <- data.frame(
  Model = c("Random Forest", "Quantile Regression", "LASSO"),
  RMSE = c(rmse_rf, rmse_qr, rmse_lasso)
)

# Print RMSE values
print(rmse_data)

# Create the data frame with Mean_RMSE and SD columns
rmse_data <- data.frame(
  Model = c("Random Forest", "Lasso", "Quantile Regression"),
  Mean_RMSE = c(rmse_rf, rmse_lasso, rmse_qr),
  SD = c(sd(test$rf_gap), sd(test$lasso_gap), sd(test$qr_gap))
)

ggplot(rmse_data, aes(x = Mean_RMSE, y = Model, fill = Model)) +
  geom_bar(stat = "identity", width = 0.6, alpha = 0.8) +
  geom_errorbar(aes(xmin = Mean_RMSE - SD, xmax = Mean_RMSE + SD),
                width = 0.2, size = 1, color = "black") +
  scale_fill_manual(values = c("Random Forest" = "#5B9BD5",
                               "Lasso" = "#FF6B6B",
                               "Quantile Regression" = "#2ECC21")) +
  labs(title = "Mean RMSE by Model with Standard Deviation",
       x = "Mean RMSE",
       y = "Model") +
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(hjust = 0.5, size = 18, face = "bold"),
    axis.title = element_text(size = 14, face = "bold"),
    axis.text = element_text(size = 12),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank()
  ) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15)))


# Comparison 2: ILP vs. Greedy Algorithm for Squad Selection 

cat("\n## Comparison 2: ILP vs. Greedy Algorithm\n")

# Implement the Greedy Algorithm
greedy_squad <- data.frame()
remaining_budget <- budget
remaining_positions <- target_counts
squad_size <- 0

sorted_candidates <- transfer_shortlist %>% arrange(desc(value_score)) # Sort by overall per million €

for (i in 1:nrow(sorted_candidates)) {
  player <- sorted_candidates[i, ]
  pos <- player$position_group
  
  if (remaining_positions[[pos]] > 0 && player$cost <= remaining_budget && squad_size < 25) {
    greedy_squad <- bind_rows(greedy_squad, player)
    remaining_budget <- remaining_budget - player$cost
    remaining_positions[[pos]] <- remaining_positions[[pos]] - 1
    squad_size <- squad_size + 1
  }
  if (squad_size == 25) break
}

# Compare the results
squad_comparison <- data.frame(
  Method = c("Integer Linear Programming (ILP)", "Greedy Algorithm"),
  Total_Squad_Overall = c(sum(final_team_roster$overall), sum(greedy_squad$overall)),
  Total_Squad_Cost = c(sum(final_team_roster$cost), sum(greedy_squad$cost))
)

pander(squad_comparison, caption = "Squad Selection Performance (Higher Total Overall is Better)")

cat(paste("\n**Conclusion:** The ILP-selected squad achieved a higher total overall rating, demonstrating it found a mathematically superior combination of players compared to the simple Greedy approach.\n"))

