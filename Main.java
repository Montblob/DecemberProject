#Below I import all hte pacages to allow me to generate graphs to display data and import the data itself

library(tidyverse)
library(caret)
library(deepnet)
library(e1071)
library(rpart.plot)
library(randomForest)
library(pROC)

  
#install.packages("recipes")#
#install.packages("caret", dependencies = TRUE)#
#install.packages("ModelMetrics")#
#install.packages("caret", dependencies = c("Depends", "Imports", "LinkingTo"))#

#Below I import the two csv files and sepearate the data into usable chunks whilst combining both files

unzip("wine+quality.zip")
red_wine <- read.csv("winequality-red.csv", sep = ";")
white_wine <- read.csv("winequality-white.csv", sep = ";")


red_wine$wine_type <- "Red"
white_wine$wine_type <- "White"


wine_data <- bind_rows(red_wine, white_wine)

wine_data$wine_type <- as.factor(wine_data$wine_type)

#Below I am inspecting the data insureing all null and duplicate values are dealt with

head(wine_data)
dim(wine_data)
str(wine_data)
summary(wine_data)


colSums(is.na(wine_data))
sum(duplicated(wine_data))

#Next I use the information I ahve just obtained to clean the data and crrate vairables to allow me to properly classify the wine and its properties

wine_data <- na.omit(wine_data)

#High quality wine is socred with a 6 and above whereas lower quality wine is scored with a 6 and below

wine_data$quality_class <- ifelse(
  wine_data$quality >= 6,
  "Higher",
  "Lower")


wine_data$quality_class <- factor(
  wine_data$quality_class,
  levels = c("Lower", "Higher"))

# I then remove the previous quality score so that no data leakage can occur when training my models
wine_data$quality <- NULL


table(wine_data$quality_class)

prop.table(table(wine_data$quality_class)) * 100

#Next I will create an 80/20 training/testing split of the data to allow me to effetivly train my models and asses their feasability 

set.seed(189)

train_index <- createDataPartition(
  wine_data$quality_class,
  p = 0.8,
  list = FALSE)

train_data <- wine_data[train_index, ]
test_data <- wine_data[-train_index, ]

dim(train_data)
dim(test_data)

prop.table(table(train_data$quality_class))
prop.table(table(test_data$quality_class))

#The first model that I will create is the KNN model

set.seed(189)

#This section is training the model
knn_model <- train(
  quality_class ~ .,
  data = train_data,
  method = "knn",
  preProcess = c("center", "scale"),
  trControl = trainControl(
    method = "cv",
    number = 10),
  tuneGrid = data.frame(
    k = seq(3, 25, by = 2)))

print(knn_model)

#Find the optimum number of neighbours
knn_model$bestTune

#Plot accuracey for different values of k
plot(knn_model)

#Predict wine quality using the test data
knn_pred <- predict(
  knn_model,
  newdata = test_data)

#Predict the probability of higher wuality wine
knn_prob <- predict(
  knn_model,
  newdata = test_data,
  type = "prob")[, "Higher"]

#Evaluate
confusionMatrix(
  knn_pred,
  test_data$quality_class,
  positive = "Higher")

#The second model which i will crete is the DNN model

library(deepnet)
library(caret)

set.seed(189)

#seperate predictors and response variables
train_x <- train_data[, names(train_data) != "quality_class"]
test_x <- test_data[, names(test_data) != "quality_class"]

dummy <- dummyVars(
  ~ .,
  data = train_x,
  fullRank = TRUE)

x_train <- predict(dummy, newdata = train_x)
x_test <- predict(dummy, newdata = test_x)

#Standardisation
scaling <- preProcess(
  x_train,
  method = c("center", "scale"))

x_train <- as.matrix(predict(scaling, x_train))
x_test <- as.matrix(predict(scaling, x_test))

#Convert to binary
y_train <- ifelse(
  train_data$quality_class == "Higher", 1, 0)

y_train <- matrix(y_train, ncol = 1)

dnn_model <- nn.train(
  x = x_train,
  y = y_train,
  hidden = c(32, 16, 8),
  activationfun = "tanh",
  learningrate = 0.1,
  momentum = 0.9,
  numepochs = 300,
  batchsize = 32,
  output = "sigm")

#Predict probabilities
dnn_prob <- as.vector(
  nn.predict(dnn_model, x_test))

summary(dnn_prob)

#Classify the probabilitys
dnn_pred <- ifelse(
  dnn_prob >= 0.5,
  "Higher",
  "Lower")

dnn_pred <- factor(
  dnn_pred,
  levels = c("Lower", "Higher"))

table(dnn_pred)

#Evaluate
confusionMatrix(
  dnn_pred,
  test_data$quality_class,
  positive = "Higher")

#My third model is a GLM

set.seed(189)

#Train GLM using Logistic regression
glm_model <- glm(
  quality_class ~ .,
  data = train_data,
  family = binomial(link = "logit"))

summary(glm_model)

#Higher quality predictions
glm_prob <- predict(
  glm_model,
  newdata = test_data,
  type = "response")

#Classify Probabilitys
glm_pred <- ifelse(
  glm_prob >= 0.5,
  "Higher",
  "Lower")

glm_pred <- factor(
  glm_pred,
  levels = c("Lower", "Higher"))

#Check Distrobutions
table(glm_pred)

#Evaluate
confusionMatrix(
  glm_pred,
  test_data$quality_class,
  positive = "Higher")

#My final model is the naive bayes model

set.seed(189)

#Training section
nb_model <- naiveBayes(
  quality_class ~ .,
  data = train_data,
  laplace = 1)

print(nb_model)

#Higher wuality predictions
nb_prob <- predict(
  nb_model,
  newdata = test_data,
  type = "raw")[, "Higher"]

#Classify Probabilitys
nb_pred <- ifelse(
  nb_prob >= 0.5,
  "Higher",
  "Lower")

nb_pred <- factor(
  nb_pred,
  levels = c("Lower", "Higher"))

#Chekc distributions
table(nb_pred)

#Evaluate
confusionMatrix(
  nb_pred,
  test_data$quality_class,
  positive = "Higher")

#The below section is a comparison of the 4 models

  #Jacks code imported
#############################
# Logistic Regression Model #
#############################

logistic_model <- glm(
  quality_class ~ .,
  data = train_data,
  family = binomial(link = "logit"))

summary(logistic_model)

# Predict probabilities on test data
logistic_prob <- predict(
  logistic_model,
  newdata = test_data,
  type = "response")

# Convert probabilities into classifications
logistic_pred <- ifelse(
  logistic_prob >= 0.5,
  "Higher",
  "Lower")

logistic_pred <- factor(
  logistic_pred,
  levels = c("Lower", "Higher"))


# Confusion matrix
confusionMatrix(
  logistic_pred,
  test_data$quality_class,
  positive = "Higher")

#################
# Decision Tree #
#################

# Fit decision tree
tree_model <- rpart(
  quality_class ~ .,
  data = train_data,
  method = "class",
  control = rpart.control(
    cp = 0.001,
    minsplit = 20,
    maxdepth = 10))

# Display model summary
print(tree_model)

# Plot decision tree
rpart.plot(
  tree_model,
  type = 2,
  extra = 104,
  fallen.leaves = TRUE,
  main = "Decision Tree for Wine Quality")

# Predict probabilities
tree_prob <- predict(
  tree_model,
  newdata = test_data,
  type = "prob")[, "Higher"]

# Convert probabilities into classifications
tree_pred <- ifelse(
  tree_prob >= 0.5,
  "Higher",
  "Lower")

tree_pred <- factor(
  tree_pred,
  levels = c("Lower", "Higher"))

# Confusion matrix
confusionMatrix(
  tree_pred,
  test_data$quality_class,
  positive = "Higher")

#########################
#    RANDOM FOREST      #
#########################

set.seed(189)

# Fit random forest
rf_model <- randomForest(
  quality_class ~ .,
  data = train_data,
  ntree = 500,
  mtry = floor(sqrt(ncol(train_data) - 1)),
  importance = TRUE)

print(rf_model)

# Plot error rate
plot(rf_model,
  main = "Random Forest Error Rate")

# Predict probabilities
rf_prob <- predict(rf_model,
                   newdata = test_data,
                   type = "prob")[, "Higher"]

rf_pred <- ifelse(
  rf_prob >= 0.5,
  "Higher",
  "Lower")

rf_pred <- factor(
  rf_pred,
  levels = c("Lower", "Higher"))

# Confusion matrix
confusionMatrix(
  rf_pred,
  test_data$quality_class,
  positive = "Higher")

# Variable importance
importance(rf_model)

# Plot variable importance
varImpPlot(
  rf_model,
  main = "Random Forest Variable Importance")

  
#############################
# Support Vector Machine    #
#############################

set.seed(189)

# Train the SVM model
svm_model <- svm(
  quality_class ~ .,
  data = train_data,
  kernel = "radial",
  cost = 1,
  gamma = 0.1,
  probability = TRUE,
  scale = TRUE)

# Display model summary
print(svm_model)

# Predict classifications
svm_pred <- predict(
  svm_model,
  newdata = test_data,
  probability = TRUE)

# Extract predicted probabilities
svm_prob <- attr(
  svm_pred,
  "probabilities"
)[, "Higher"]

# Convert predictions into factors
svm_pred <- factor(
  svm_pred,
  levels = c("Lower", "Higher"))

# Evaluate the model
confusionMatrix(
  svm_pred,
  test_data$quality_class,
  positive = "Higher")
  
#EDA

#Quality and numerical predictors
boxplot_data <- train_data %>%
  select(quality_class, where(is.numeric)) %>%
  pivot_longer(
    cols = -quality_class,
    names_to = "Predictor",
    values_to = "Value")

#Compare disteobutions of predictors in different qualtiy classes
ggplot(boxplot_data, aes(x = quality_class,
                         y = Value,
                         fill = quality_class)) +
  geom_boxplot() +
  facet_wrap(~ Predictor, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = c(
    "Lower" = "steelblue",
    "Higher" = "orange")) +
  labs(
    title = "Predictor Distributions by Wine Quality",
    x = "Wine Quality",
    y = "Predictor Value") +
  theme_minimal() +
  theme(legend.position = "none")

#Boxplot for presentation


ggplot(
  boxplot_data %>%
    filter(Predictor %in% c(
      "alcohol",
      "volatile.acidity",
      "density",
      "chlorides"
    )),
  aes(x = quality_class,
      y = Value,
      fill = quality_class)
) +
  geom_boxplot() +
  facet_wrap(~ Predictor,
             scales = "free_y",
             ncol = 2) +
  scale_fill_manual(values = c(
    "Lower" = "steelblue",
    "Higher" = "orange"
  )) +
  labs(
    title = "Key Predictors of Wine Quality",
    x = "Wine Quality",
    y = "Predictor Value"
  ) +
  theme_minimal(base_size = 16) +
  theme(legend.position = "none")

#Calculate accuraceys
knn_accuracy <- mean(knn_pred == test_data$quality_class)
dnn_accuracy <- mean(dnn_pred == test_data$quality_class)
glm_accuracy <- mean(glm_pred == test_data$quality_class)
nb_accuracy <- mean(nb_pred == test_data$quality_class)
tree_accuracy <- mean(tree_pred == test_data$quality_class)
rf_accuracy <- mean(rf_pred == test_data$quality_class)
svm_accuracy <- mean(svm_pred == test_data$quality_class)
  
#Calculate baseline accuracy
baseline <- max(prop.table(table(test_data$quality_class)))

#DF creation
accuracy_data <- data.frame(
  Model = c(
    "KNN",
    "Deep Neural Network",
    "GLM",
    "Naive Bayes",
    "Decision Tree",
    "Support Vector Machine",
    "Random Forest"),
  Accuracy = c(
    knn_accuracy,
    dnn_accuracy,
    glm_accuracy,
    nb_accuracy,
    tree_accuracy,
    rf_accuracy,
    svm_accuracy) * 100)

#Plot model accuracies
ggplot(accuracy_data, aes(x = Model, y = Accuracy, fill = Model)) +
  geom_col(width = 0.6) +
  
  geom_text(
    aes(label = paste0(round(Accuracy, 2), "%")),
    vjust = -0.5,
    size = 5) +
  
  geom_hline(
    yintercept = baseline * 100,
    colour = "red",
    linetype = "dashed",
    linewidth = 1) +
  
  scale_fill_manual(values = c(
    "KNN" = "steelblue",
    "Deep Neural Network" = "orange",
    "GLM" = "darkgreen",
    "Naive Bayes" = "purple",
    "Decision Tree" = "brown",
    "Random Forest" = "turquoise",
    "Support Vector Machine" = "darkred")) +
  
  scale_y_continuous(
    limits = c(0, 100),
    breaks = seq(0, 100, 10)) +
  
  labs(
    title = "Classification Model Accuracy Comparison",
    subtitle = paste0(
      "Red dashed line = Baseline accuracy (",
      round(baseline * 100, 2), "%)"),
    x = "Classification Model",
    y = "Accuracy (%)") +
  
  theme_minimal() +
  theme(legend.position = "none")
