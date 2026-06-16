# Customer Segmentation using K-Means Clustering

## Project Overview

This project uses K-Means Clustering, an unsupervised machine learning algorithm, to segment customers into distinct groups based on their purchasing behavior. The analysis helps businesses understand customer patterns and create targeted marketing strategies.

## Objective

To group customers into meaningful segments such as:

- High Income, High Spending Customers
- High Income, Low Spending Customers
- Low Income, High Spending Customers
- Low Income, Low Spending Customers
- Average Customers

## Dataset

Dataset: Mall Customers Dataset

Features Used:
- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow

1. Load and explore the dataset
2. Perform data cleaning
3. Select relevant features
4. Apply K-Means Clustering
5. Determine optimal clusters using Elbow Method
6. Evaluate clustering using Silhouette Score
7. Visualize customer segments
8. Generate cluster insights

## Machine Learning Algorithm

### K-Means Clustering

K-Means groups similar customers together by minimizing the distance between data points and cluster centroids.

## Results

- Identified distinct customer segments based on income and spending behavior.
- Used Elbow Method to determine the optimal number of clusters.
- Visualized customer groups using scatter plots.
- Generated actionable insights for customer targeting and marketing.

## Key Insights

- Premium Customers: High Income & High Spending
- Budget Customers: Low Income & Low Spending
- Careful Spenders: High Income & Low Spending
- Impulsive Buyers: Low Income & High Spending
- Average Customers: Moderate Income & Spending

## Future Enhancements

- Add more customer features for better segmentation.
- Compare K-Means with Hierarchical Clustering and DBSCAN.
- Build an interactive dashboard using Streamlit.

## Author

Poojitha
Machine Learning Intern
