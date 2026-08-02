import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import missingno as msno
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, 
    confusion_matrix,
    recall_score,
    classification_report,
    precision_score,
    f1_score) 
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

df = pd.read_excel("Titanic.xlsx")  # Loading Datasets

print(f"5 random samples are:\n {df.sample(5)} \n")  # This displays 5 random samples
print(f"The first 5 rows of the data are \n {df.head(5)} \n") # This displays the first 5 rows

sns.heatmap(df.isnull(), cbar=False, cmap='viridis')  # Display of the heatmap of the dataset
plt.show()


# From the visualization section, we have to drop the unnamed column together with the cabin since almost all the data for that columns aremissing
# We have to impute the age too, using 
df = df.drop(columns=['Cabin' ])  # Drops the Cadin secton
df = df.drop(df.columns[df.columns.str.contains("Unnamed")], axis=1)  # Drops any column that starts with Unnamed
print(df.head(5)) # Dispaly the first 5 cloumns to see if the dropped columns still exist

#  Now Imputing the age
df['Age'] = df.groupby(["Pclass", "Sex"])["Age"].transform(lambda x: x.fillna(x.median()))  # Forward fill median imputation by Pclass and sex
print(df.head(5)) # Displays the first 5 columns of the dataset to see the behavour of the colimn after the imputation

sns.heatmap(df.isnull(), cbar=False, cmap='viridis')  # Display of the heatmap of the dataset
plt.show()       # We want to see if there are any missing values

# After the visualizaton, the Embarked column has to be imputed since it has 889 out of 891 rows and for our model to be accurate, we have to do this
df["Embarked"] = df.groupby(["Pclass", "Sex"])["Embarked"].transform(lambda x: x.fillna(x.mode()[0]))   # Mode imputation for non-numeric columns
# Mode()  Returns a Series and [0] selects the most frequent value.

sns.heatmap(df.isnull(), cbar=False, cmap='viridis')  # Display of the heatmap of the dataset
plt.show()       # We want to see if there are any missing values

msno.bar(df)          # Bar Chart visualization of missing values
plt.show()

# After the Visualization, It seems everything is ok, SO we can now move to the next phase which is training our model.
# But before we do that, lets take a good look at the our columns and eleminate the noise before training the model
df = df.drop(columns=["PassengerId", "Name", "Ticket"]) # Eleminating the noise 
print(df.head(5)) # Dispaying the first 5 rows of each column

# Let's group two cloumns into one : This is called feature engineering
# SibSp = Siblings or Spouse, This shows the number of family members or spouse one was travelling with
# Par = Parents or children , This shows whether one was travelling with a single, both or was travelling alone
# We add this together to come up with a new column which will name FamSize
df["FamSize"] = df["SibSp"] + df["Parch"] + 1 # Why +1 because this adds the person on board together with the the specified columns to give FamSize

# Now creating another column for those who were travelling alone
df["IsAlone"] = (df["FamSize"] == 1 ).astype(int)
print(df.head(5))  # Displays the first 5 rows. This is for us to see the nature of our dataframe

print(df.describe())
df.info()

# Now checking for duplicates
print(f"The duplicates are: \n {df.duplicated().sum()}") # Since we've got about 118 duplicates, we have to drop some
df = df.drop_duplicates(keep="first")
print(f"The duplicates are: \n {df.duplicated().sum()}")  # Now that the duplicates are 0, let us check the summary of or dataset

print(f"The summary of the data is: \n {df.describe()} \n") # Now  the duplicates has been removed
df.info()

# We moved forward to handle outliers
# Boxplot for the fare to check for outliers
plt.figure(figsize=(5, 4))
plt.boxplot(df["Fare"])      # This is for us to visualize the fare to see the outliers
plt.title("A Boxplot for Fare")
plt.show()

# Boxplot for the Age to check for outliers
plt.figure(figsize=(5, 4))
plt.boxplot(df["Age"])       # This is for us to visualize the age to see the outliers
plt.title("A Boxplot for Age")
plt.show()

#  Now Using the  IQR(InterQuartile Range) method for detection outliers for fare
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = df[(df["Fare"]  < lower_bound ) | (df["Fare"] > upper_bound)] 

print(f"The outliers are: \n {outliers} \n")

# For Age 
Q1 = df["Age"].quantile(0.25)
Q3 = df["Age"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers_age = df[(df["Age"]  < lower_bound ) | (df["Age"] > upper_bound)] 

print(f"The outliers are: \n {outliers_age} \n")

# Since machine learning models works with numerical data, we have to convert the categorical data
# To do this, we use label encoding for Sex column since it has only two variables : Female and male
# Label encoding for Sex
df["Sex"] = df["Sex"].map({"male":0, "female":1 })

# Using OneHotEncoder for Embarked
df = pd.get_dummies(df, columns=["Embarked"], dtype=int)


# Now we are looking at the correlation
corr = df.corr(numeric_only=True)
print(corr)

sns.heatmap(corr,
            annot= True,       #  Overhere, we want to see the relationship between the columns
            cmap="coolwarm")
plt.show()

# Now we will be using the logsitc regression method to predict the survivors
X = df.drop("Survived", axis=1) # These are our features, only the survived column will be dropped but everything will be intact
y = df["Survived"]     # y is said to be the target which is "Survived"

X_train, X_test, y_train, y_test = train_test_split(X, y , test_size=0.2, random_state=42)  # Right here we have to splitthe data into training data and testing data
                                                           # test_size represents the size of the testing data which is 0.2 or 20% of our overall data
log_reg = LogisticRegression(max_iter=1000)         # Representing LogisticRegression as log_reg
tree = DecisionTreeClassifier(random_state=42)                     # Representing DecisionTreeClassifier as tree
gaussian_nb = GaussianNB()                          # Representing GaussianNB
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

def evaluate_model(model, 
                   X_train, 
                   X_test, 
                   y_train, 
                   y_test):
    model.fit(X_train, y_train)           # Loading our trainning data into th model
    y_pred = model.predict(X_test)        # Testing the model on unseen data

    accuracy = accuracy_score(y_test, y_pred)   
    f1 = f1_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)   # These are evaluation metrics
    precision  = precision_score(y_test, y_pred)
    conf_matrix  =  confusion_matrix(y_test, y_pred)     
    

        # Print results
    print("=" * 50)
    print(f"{model} Results")
    print("=" * 50)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("\nConfusion Matrix")
    print(conf_matrix)
    print("\nClassification Report")
    print(report)

    return {
        "accuracy" : accuracy,
        "f1"  : f1,
        "recall" : recall,
        "report" : report,
        "conf_matrix"  : conf_matrix,
        "Precision" : precision
    }


log_results = evaluate_model(log_reg,
               X_train_scaled,
               X_test_scaled,
               y_train,
               y_test)

decision_results =evaluate_model(tree, 
               X_train, 
               X_test, 
               y_train, 
               y_test)

gaussian_results = evaluate_model(gaussian_nb,
               X_train_scaled,
               X_test_scaled,
               y_train,
               y_test)

