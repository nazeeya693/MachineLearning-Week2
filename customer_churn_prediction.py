# Step 1: Import Libraries and Load Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print("Dataset Shape:", data.shape)
print(data.head())
data.info()


# Step 2: Data Cleaning
# Check missing values before cleaning
print("Missing Values Before Cleaning:")
print(data.isnull().sum())
# Convert TotalCharges into numeric format
data['TotalCharges'] = pd.to_numeric(
    data['TotalCharges'], errors='coerce'
)
# Remove duplicate records
data = data.drop_duplicates()
# Remove rows with missing values
data = data.dropna(
    subset=['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
)
# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(data.isnull().sum())
# Display cleaned dataset shape
print("\nCleaned Dataset Shape:", data.shape)


# Step 3: Feature Selection and Target Selection
# Select important customer features
features = [
    'tenure',
    'MonthlyCharges',
    'TotalCharges',
    'Contract',
    'InternetService',
    'PaymentMethod',
    'OnlineSecurity',
    'TechSupport',
    'PaperlessBilling'
]
# Independent variables
X = data[features].copy()
# Dependent variable
y = data['Churn'].map({'Yes': 1, 'No': 0})
# Display selected features
print("Selected Features:")
print(X.head())
# Display target variable
print("\nTarget Variable:")
print(y.head())
# Check dimensions
print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Step 4: Categorical Data Preprocessing
# Convert categorical columns into numerical values
X_enc = pd.get_dummies(X, drop_first=True)
# Display encoded dataset
print("Encoded Dataset:")
print(X_enc.head())
# Check dataset dimensions
print("\nEncoded Dataset Shape:", X_enc.shape)
# Check data types
print("\nData Types:")
print(X_enc.dtypes)


# Step 5: Train-Test Splitting
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_enc,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# Display dataset sizes
print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
# Step 5.2: Feature Scaling
# Select numerical columns
cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
# Create StandardScaler
scaler = StandardScaler()
# Scale training and testing data
X_train[cols] = scaler.fit_transform(X_train[cols])
X_test[cols] = scaler.transform(X_test[cols])
print("\nFeature Scaling Completed Successfully!")
# Display scaled data
print("\nScaled Training Data:")
print(X_train.head())



# Step 6: Train Logistic Regression Model
# Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)
# Train the model
model.fit(X_train, y_train)
# Display model parameters
print("Model Training Completed Successfully!")
print("\nModel Intercept:")
print(model.intercept_)
print("\nModel Coefficients:")
print(model.coef_)


# Step 7: Predict Customer Churn
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

result = pd.DataFrame({
    'Actual Churn': y_test.values,
    'Predicted Churn': y_pred,
    'Churn Probability': np.round(y_prob, 3)
})
print("Customer Churn Predictions:")
print(result.head(10))


# Step 8: Model Evaluation
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
print("Model Accuracy:", round(acc * 100, 2), "%")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Step 9: Confusion Matrix Heatmap
import seaborn as sns
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Churn', 'Churn'],
    yticklabels=['No Churn', 'Churn']
)
plt.xlabel('Predicted Values')
plt.ylabel('Actual Values')
plt.title('Confusion Matrix - Customer Churn Prediction')
plt.show()









