Welcome to the machine-learning wiki!


The best machine learning algorithm for a low-power computer will depend on the specific constraints of the computer and the characteristics of the data you are working with. Some factors to consider when choosing an algorithm for a low-power computer include:

## Training time: 
Some algorithms are more computationally intensive and may take longer to train, which may not be suitable for a low-power computer.

## Memory requirements: 
Some algorithms require a large amount of memory to store data and model parameters, which may be a problem on a low-power computer with limited memory.

## Prediction time: 
Some algorithms are faster at making predictions than others, which may be important if you need to make predictions in real-time on a low-power computer.

## Accuracy: Of course, you will also want to consider the accuracy of the algorithm, as well as its ability to generalise to new data.

## For a low-power computer with an 8-bit CPU such as the Z80, and a 4 MHz clock speed, 
you will want to choose machine learning algorithms that are very fast and have low memory requirements. Some options you may want to consider include:

## Decision trees: 
Decision trees are simple, interpretable models that can be used for both classification and regression tasks. They are fast to train and make predictions, and have low memory requirements. Decision trees are a type of supervised learning algorithm that can be used for classification and regression tasks. They work by building a tree-like model of decisions based on the features of the data. Each internal node in the tree represents a decision based on the value of a particular feature, and each leaf node represents a prediction or class label.

To build a decision tree, the algorithm begins at the root node and splits the data into different groups based on the most important feature. The process is then repeated recursively on each subgroup until a leaf node is reached.

Here is an example of pseudocode for a decision tree algorithm:
```
def build_tree(data, labels):
  # If all the labels are the same, return the label
  if labels.count(labels[0]) == len(labels):
    return labels[0]

  # If the data is empty, return the most common label
  if len(data) == 0:
    return most_common_label(labels)

  # Choose the best feature to split on
  best_feature = choose_best_feature(data)

  # Create a new tree with the best feature as the root node
  tree = {best_feature: {}}

  # Split the data into subgroups based on the best feature
  subgroups = split_data(data, best_feature)

  # Recursively build the tree for each subgroup
  for value, group in subgroups.items():
    tree[best_feature][value] = build_tree(group, labels)

  return tree

def classify(tree, data):
  # If the tree is a leaf node, return the label
  if not isinstance(tree, dict):
    return tree

  # Get the value of the root node's feature
  root_feature = next(iter(tree))
  feature_value = data[root_feature]

  # Recursively classify the data using the subtree corresponding to the feature value
  subtree = tree[root_feature][feature_value]
  return classify(subtree, data)

```
This pseudocode defines a function called "build_tree" that takes as input a dataset and a list of labels, and returns a decision tree. The function first checks if all the labels are the same, in which case it returns the label. If the data is empty, it returns the most common label. If neither of these conditions is met.

To use the decision tree algorithm, you will need to implement the following helper functions:

"choose_best_feature": This function takes a dataset as input and returns the index of the feature that is most useful for splitting the data. There are several ways to determine which feature is the best, such as using information gain or gini impurity.

"split_data": This function takes a dataset and a feature index as input, and returns a dictionary of subgroups split on the value of the feature.

"most_common_label": This function takes a list of labels as input and returns the label that appears most frequently in the list.

Here is an example of how you might use the decision tree algorithm to classify a new sample:
```
# Build the decision tree using the training data
tree = build_tree(train_data, train_labels)

# Classify the new sample using the decision tree
prediction = classify(tree, new_sample)
```
## example problem that you can solve using a decision tree with integer data:

Suppose you have a dataset of students with three features:

Age (integer, in years)
Height (integer, in centimeters)
Weight (integer, in kilograms)
The task is to predict whether a student is male or female based on their age, height, and weight.

You can build a decision tree to solve this problem as follows:

Collect and preprocess the data: Collect a dataset of student ages, heights, and weights, along with labels indicating the student's gender. You may need to clean and organize the data before you can use it to train the decision tree.

Choose the best feature to split on: At each node of the decision tree, you will need to choose the feature that is most useful for splitting the data. You could use information gain or gini impurity to determine which feature is the best.

Split the data: Once you have chosen the best feature, you can split the data into subgroups based on the value of the feature. For example, if you choose height as the best feature, you could split the data into two subgroups: students with height less than or equal to the median height, and students with height greater than the median height.

Build the tree: You can then recursively build the decision tree by repeating steps 2 and 3 on each subgroup until all the data is classified.

Classify new samples: To classify a new student based on their age, height, and weight, you can simply follow the decision tree starting at the root node, and making a decision at each internal node based on the value of the chosen feature. The final decision (male or female) is made at the leaf node.




## k-nearest neighbours: 
The k-nearest neighbours algorithm is a simple, non-parametric method that can be used for both classification and regression. It makes predictions based on the majority class of the nearest training points, and is relatively fast to train and make predictions.
the prediction for a given data point is based on the class of its nearest neighbors. The number of nearest neighbors to consider is determined by the parameter k. For classification, the predicted class for the data point is the most common class among the k nearest neighbors. For regression, the predicted value for the data point is the average of the values of the k nearest neighbors.

The KNN algorithm is considered a non-parametric method, which means that it makes no assumptions about the underlying distribution of the data. It is a simple and flexible approach that can be used for both classification and regression tasks.

One advantage of the KNN algorithm is that it is relatively fast to train, as it does not require any complex parameter fitting. It is also relatively fast to make predictions, as it only requires calculating the distances between the test data point and the training data points.

However, the KNN algorithm can be sensitive to the choice of k and can be affected by the presence of outliers in the data. It can also perform poorly on high-dimensional data, as the distance between points can be dominated by a few dimensions that are unrelated to the target variable.

## Linear models: 
Linear models, such as linear regression and logistic regression, are simple and fast to train and make predictions. They have low memory requirements and can handle integer data well.

Linear models are a type of machine learning algorithm that make predictions based on a linear combination of input features. In the case of linear regression, the goal is to predict a continuous value (e.g. price of a house, weight of an object). In the case of logistic regression, the goal is to predict a binary outcome (e.g. whether an email is spam or not).

Linear models are simple because they only make use of a linear combination of the input features, rather than using more complex non-linear functions. This makes them easier to understand and interpret, and also makes them faster to train and make predictions with.

Linear models can handle integer data well because they do not require that the data be transformed in a particular way (e.g. by scaling or normalization). They can also handle large numbers of features and cases efficiently, making them suitable for use with large datasets.

Linear models have low memory requirements because they only require that the coefficients of the linear combination be stored in memory, rather than the entire dataset. This makes them well-suited for use in resource-constrained environments, such as on mobile devices.

In general, linear models are a good choice for simple, fast, and efficient prediction tasks, particularly when working with small datasets of integer data.

## Naive Bayes classifiers: 
Naive Bayes classifiers are probabilistic models that are based on the assumption that the features of the data are independent of one another. They are simple, fast to train and make predictions, and have low memory requirements.

Naive Bayes classifiers are a type of machine learning algorithm that are based on the concept of conditional probability. They are called "naive" because they make the simplifying assumption that the features of the data are independent of one another. This means that the probability of a feature occurring is not affected by the presence or absence of other features.

Despite this strong assumption, Naive Bayes classifiers are often surprisingly effective, especially for simple classification tasks with a small number of features. They are fast to train and make predictions, and have low memory requirements, making them well-suited for use with small datasets.

One advantage of Naive Bayes classifiers is that they are relatively simple to implement and can be trained and used with just a few lines of code. They are also robust to missing data and can handle a large number of features efficiently, making them suitable for use with high-dimensional datasets.

In general, Naive Bayes classifiers are a good choice for simple classification tasks with small, integer datasets. However, it is important to keep in mind that the assumption of feature independence may not always hold, and in such cases, the performance of a Naive Bayes classifier may be less accurate compared to other algorithms.

It is important to note that the choice of algorithm will depend on the specific characteristics of your data and the task you are trying to solve. You may need to try out several algorithms to find the one that works best for your particular situation.

## Ref
- https://scikit-learn.org/stable/modules/tree.html
- https://en.wikipedia.org/wiki/Decision_tree_learning
- https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm
- https://en.wikipedia.org/wiki/Linear_model
- https://www.spiceworks.com/tech/artificial-intelligence/articles/linear-regression-vs-logistic-regression/
- https://en.wikipedia.org/wiki/Naive_Bayes_classifier, https://www.youtube.com/watch?v=H3EjCKtlVog
