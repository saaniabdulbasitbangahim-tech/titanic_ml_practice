🎯 Project Objectives

This project demonstrates an end-to-end supervised machine learning workflow 
using the Titanic dataset. It includes data preprocessing, exploratory data analysis, 
feature engineering, model training, and evaluation using Logistic Regression, Decision Tree, 
and Gaussian Naive Bayes. The project emphasizes understanding model behavior and selecting 
appropriate evaluation metrics rather than relying solely on accuracy

The main objectives of this project were to:

I Learned a complete machine learning workflow.
I also applied my knowledge in handling missing values appropriately.
I performed  feature engineering, and the new features I added were IsAlone and FamSize.
I also encoded categorical variables, since ml does not handle categorical variable.
I also detected and analyze outliers using boxplot and the InterquartileRange(IQR).
I compared multiple supervised learning algorithms and learned their trade-offs.
I also evaluate models using appropriate performance metrics instead of relying solely on accuracy.

Project Structure

Titanic-ML-Practice/

│
├── Titanic.xlsx

├── main.py

├── pyproject.toml

├── README.md

├── .gitignore


⚙️ Workflow

The project followed the following machine learning pipeline:

1. Data Loading
I loaded the Titanic dataset using Pandas.
2. Exploratory Data Analysis (EDA)
I also displayed dataset summary.
I also visualized missing values using heatmaps.
I also examined correlations to check how survival depends on certain features.
I also Identified duplicate records.
I also visualized outliers using boxplots.
3. Data Cleaning
Removed unnecessary columns.
Imputed missing Age values using grouped median.
Imputed Embarked values using grouped mode.
Removed duplicate rows.
4. Feature Engineering

Created two new features:

FamSize = SibSp + Parch + 1

IsAlone = Indicates whether a passenger travelled alone

These features capture family-related information that may influence survival.

5. Feature Encoding
Label Encoding for Sex
Pandas get_dummies Encoding for Embarked


6. Feature Scaling

StandardScaler was applied before training algorithms that benefit from feature scaling.

7. Model Training

Three models were trained:

Logistic Regression

Decision Tree

Gaussian Naive Bayes


8. Model Evaluation

Each model was evaluated using:

Accuracy

Precision

Recall

F1 Score

Confusion Matrix

Classification Report

A reusable evaluation function was created to avoid code repetition and simplify future experiments.

🤖 Models Used

Logistic Regression

A linear classification algorithm that predicts survival probabilities.

Why it was chosen

Strong baseline model
Interpretable
Performs well on linearly separable data

Out of the 3 supervised algorithms I trained, Logistic Regression won
Why ??
Logistic Regression was expected to perform well because the Titanic 
dataset contains several approximately linear relationships after preprocessing


Decision Tree

A tree-based classifier that makes predictions by recursively splitting the dataset.

Why it was chosen

Easy to interpret
Handles nonlinear relationships
Does not require feature scaling


Gaussian Naive Bayes

A probabilistic classifier based on Bayes' Theorem.

Why it was chosen

Fast to train
Effective on continuous features
Good baseline probabilistic model


📊 Results

Model	                | Accuracy  	|Precision	  |Recall	    |F1 Score

Logistic Regression	  | 0.8000	    |0.8545	      | 0.6714	  | 0.7520

Decision Tree	        | 0.6839	    |0.6842	      | 0.5571	  | 0.6142

Gaussian Naive Bayes  | 0.7290	    |0.7593	      | 0.5857	  | 0.6613


Best Performing Model

Logistic Regression

Logistic Regression achieved the best overall balance across Accuracy, Precision, Recall, and F1 Score, making it the strongest performer on this dataset

📚 Lessons Learned

This project taught me much more than simply training machine learning models.

Some key lessons include:

Accuracy alone is not sufficient when evaluating classifiers.

Recall and F1 Score become especially important in applications where missing positive cases has serious consequences.

Feature engineering can significantly improve model performance.

Proper preprocessing is essential before model training.

Decision Trees are intuitive but can easily overfit.

Gaussian Naive Bayes assumes feature independence, which may not hold for real-world datasets like Titanic.

Writing reusable functions makes machine learning code cleaner, easier to maintain, and more scalable.


🚀 Future Improvements

Future work on this project includes:

Implementing Random Forest

Exploring Gradient Boosting

Experimenting with XGBoost

Performing Hyperparameter Tuning

Using Cross Validation

Applying Feature Selection techniques

Building an interactive prediction application using Streamlit or Flask


🛠️ Technologies Used

Python

Pandas

Matplotlib

Seaborn

Missingno

Scikit-learn


👨‍💻 Author

Abdul-Basit Bangahim Saani

Machine Learning Enthusiast | Python Developer | AI Learner
