import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("Diabetes_prediction.csv")   # CSV file same folder-la irukkanum

# Last column = Target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred) * 100)

# Prediction
print("\nEnter values:")

values = []
for col in X.columns:
    values.append(float(input(f"{col}: ")))

new_data = scaler.transform([values])
result = model.predict(new_data)

if result[0] == 1:
    print("\n🩺 Diabetic")
else:
    print("\n✅ Non-Diabetic")