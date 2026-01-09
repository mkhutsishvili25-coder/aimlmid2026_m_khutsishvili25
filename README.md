-------------Finding the correlation-----------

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




---------------Spam email detection---------------




![confusion_matrix_heatmap.png](outputs/confusion_matrix_heatmap.png)
![feature_importance.png](outputs/feature_importance.png)