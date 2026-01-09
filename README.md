### Finding the correlation

Step 1: Data Collection
The data points were collected manually from the provided online graph,
by hovering over each blue dot and recording its displayed coordinates.
The points were extracted from left to right to ensure consistency.
Each data point represents one observation in the dataset.

Step 2: Data Preparation
The extracted coordinates were stored as numerical arrays in Python using the NumPy library.
Two arrays were created:
X: representing the horizontal axis values
Y: representing the vertical axis values
These arrays were used as input for both correlation calculation and visualization.

Step 3: Pearson Correlation Coefficient Calculation
To measure the linear relationship between the variables,
Pearson’s correlation coefficient (r) was calculated.
In the implementation, NumPy’s corrcoef() function was used to compute the coefficient efficiently and accurately. 
The resulting value of r ≈ -0.670 indicates a moderate negative linear correlation between X and Y.

Step 4: Data Visualization
A scatter plot was created using the Matplotlib library to visually represent the relationship between the variables.
Each blue dot corresponds to one data point from the dataset.
The plot includes labeled axes and a title displaying the calculated Pearson correlation coefficient.
The visualization was saved as a PNG image file (correlation_scatter.png) 
to ensure that it can be displayed automatically within this README file without requiring code execution.

Step 5: Interpretation
The negative value of Pearson’s correlation coefficient shows that as the values of X increase,
the values of Y tend to decrease.
The scatter plot confirms this trend visually, supporting the numerical result.

![correlation_scatter.png](correlation_scatter.png)




## Spam Email Detection

### The dataset was split into **70% training data** and **30% testing data** to train and evaluate the logistic regression model.


## Class Label Definition

The dataset uses a binary class label for email classification. 
A label value of **0** corresponds to a legitimate email, while a label value of **1** corresponds to a spam email. 
This encoding is consistently used during model training, validation, and prediction.





### Confusion Matrix Heatmap
The confusion matrix heatmap visualizes the performance of the logistic regression model on the 30% test dataset by comparing actual and predicted classes.
The high values on the diagonal indicate that most legitimate and spam emails are correctly classified, while the low off-diagonal values show a small number of misclassifications.
This demonstrates that the model performs well in distinguishing spam from legitimate emails.

![confusion_matrix_heatmap.png](outputs/confusion_matrix_heatmap.png)

The model achieved an accuracy of **96.67%** on the 30% test dataset.



### Feature Importance (Logistic Regression Coefficients)


The feature importance bar chart shows the logistic regression coefficients sorted by their absolute values,
highlighting which features have the strongest influence on the classification decision. Features such as links,
spam_word_count, and capital_words have the highest coefficients, indicating they are strong indicators of spam emails.
Features with smaller coefficients contribute less to the model’s decision.
![feature_importance.png](outputs/feature_importance.png)



## Email Text Classification
To classify a new email message,
the application reads raw email text and extracts the same feature set used in the dataset: total number of words (words),
number of URLs (links), number of fully-uppercase words (capital_words), and the count of common spam keywords (spam_word_count).
These extracted feature values are placed into a DataFrame using the same column order as the training data,
and the trained logistic regression model predicts whether the email is spam or legitimate.


## Spam Email Classification Example
### Composed Spam Email

```text
CONGRATULATIONS!!! YOU ARE A WINNER!!!
Click here to claim your FREE CASH prize now:
https://free-money-now.com
LIMITED OFFER – ACT NOW!!!
```

### Classification Result
The model classified this email as **spam (class = 1)** with a very high probability.
### Explanation
This email was intentionally designed to resemble spam by including multiple spam-indicative features,
such as a hyperlink, a high number of spam-related keywords (e.g., “FREE”, “WINNER”, “CASH”), and excessive use of capital letters.
These characteristics resulted in high values for the `links`, `spam_word_count`, and `capital_words` features, leading the logistic regression model to confidently classify the email as spam.



## Legitimate Email Classification Example
### Composed Legitimate Email

```text
Subject: Meeting agenda for tomorrow

Hello team,

Please find the agenda for tomorrow’s project meeting attached.
We will review the weekly progress and discuss next steps.

Best regards,
Maria
```

## Classification Result
The model classified this email as legitimate (class = 0).

### Explanation
This email was written to represent a normal business message and avoids common spam indicators.
It contains no hyperlinks, minimal use of capitalized words, and does not include spam-related keywords,
resulting in low values for links, spam_word_count, and capital_words.
Because the extracted features resemble legitimate emails in the dataset, the logistic regression model predicts class 0.