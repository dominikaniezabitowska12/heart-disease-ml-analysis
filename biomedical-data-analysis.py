import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

df = pd.read_csv("heart_disease_uci.csv")
df.info()

#Complementing data
df["trestbps"] = df["trestbps"].fillna(df["trestbps"].mean())
df["chol"] = df["chol"].fillna(df["chol"].mean())
df["fbs"] = df["fbs"].fillna(df["fbs"].mode()[0])
df["restecg"] = df["restecg"].fillna(df["restecg"].mode()[0])
df["thalch"] = df["thalch"].fillna(df["thalch"].mean())
df["exang"] = df["exang"].fillna(df["exang"].mode()[0])
df["oldpeak"] = df["oldpeak"].fillna(df["oldpeak"].mean())
df["ca"] = df["ca"].fillna(df["ca"].mode()[0])
df["thal"] = df["thal"].fillna(df["thal"].mode()[0])
df["slope"] = df["slope"].fillna(df["slope"].mode()[0])

print(df["num"].value_counts())

#Diagrams
df["target"] = (df["num"] > 0).astype(int)

sns.countplot(x="target", data=df)
plt.title("Distribution of Heart Disease Cases")
plt.xlabel("Num (0 = no disease, >0 = disease)")
plt.ylabel("Number of patients")
plt.show()

sns.boxplot(x="target", y="age", data=df)
plt.title("Age distribution of patients")
plt.xlabel("Num (0 = no disease, >0 = disease)")
plt.ylabel("Age of patients")
plt.show()

sns.boxplot(x="target", y="chol", data=df)
plt.title("Cholesterol vs heart disease")
plt.xlabel("Num (0 = no disease, >0 = disease)")
plt.ylabel("Cholesterol value of patients")
plt.show()


sns.boxplot(x="target", y="thalch", data=df)
plt.title("Maximum heart rate and disease")
plt.xlabel("Num (0 = no disease, >0 = disease)")
plt.ylabel("Maximum heart rate value of patients")
plt.show()

sns.pairplot(df[["age","chol","thalch","target","trestbps"]], hue="target")
plt.show()

plt.figure(figsize = (10,6))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", annot=False)
plt.show()

print(df.groupby("num")["age"].mean())

#Machine learning
features= ["age","thalch","chol","trestbps","oldpeak"]
x = df[features]
y = df["target"]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size= 0.2, random_state= 42, stratify=y)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)


model = LogisticRegression(max_iter=1000)
model.fit(x_train,y_train)

y_predict = model.predict(x_test)
print(f"Accuracy score: {accuracy_score(y_test, y_predict):.3f}")
print(classification_report(y_test, y_predict))

cm = confusion_matrix(y_test, y_predict)
sns.heatmap(cm, annot = True, fmt= "d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

y_prob = model.predict_proba(x_test)[:,1]
auc = roc_auc_score(y_test, y_prob)
print(f"ROC-AUC: {auc:.3f}")
