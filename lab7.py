
# ==========================================
# ITA202 - LAB 7
# BAI 1: RANDOM FOREST CLASSIFIER
# ==========================================

# Import thu vien
import pandas as pd
from sklearn.datasets import load_wine

# Tai tap du lieu Wine
wine = load_wine()

# Chia du lieu thanh dac trung X va nhan y
X = wine.data
y = wine.target

# Hien thi thong tin du lieu
print("TEN CAC DAC TRUNG:")
print(wine.feature_names)

print("\nKICH THUOC DU LIEU:")
print("X:", X.shape)
print("y:", y.shape)

print("\nTEN CAC LOP:")
print(wine.target_names)

# ==========================================
# BAI 1 - BUOC 2: CHIA DU LIEU TRAIN/TEST
# ==========================================

from sklearn.model_selection import train_test_split

# Chia du lieu theo ty le 80% train va 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Hien thi kich thuoc cac tap du lieu
print("\n===== KET QUA CHIA DU LIEU =====")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# ==========================================
# BAI 1 - BUOC 3: HUAN LUYEN MO HINH
# ==========================================

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Khoi tao mo hinh Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)

# Khoi tao mo hinh Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Huan luyen Decision Tree
dt_model.fit(X_train, y_train)

# Huan luyen Random Forest
rf_model.fit(X_train, y_train)

# Du doan tren tap Test
dt_predictions = dt_model.predict(X_test)
rf_predictions = rf_model.predict(X_test)

# Tinh do chinh xac
dt_accuracy = accuracy_score(y_test, dt_predictions)
rf_accuracy = accuracy_score(y_test, rf_predictions)

# Hien thi ket qua
print("\n===== SO SANH MO HINH =====")

print("Decision Tree Accuracy:", round(dt_accuracy, 4))
print("Random Forest Accuracy:", round(rf_accuracy, 4))

# ==========================================
# BAI 2: XAY DUNG PIPELINE HOAN CHINH
# ==========================================

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Tao du lieu gia co gia tri NaN
X_demo = np.array([
    [1.0, 2.0, np.nan],
    [2.0, 3.0, 4.0],
    [3.0, np.nan, 5.0],
    [4.0, 5.0, 6.0],
    [5.0, 6.0, 7.0],
    [6.0, 7.0, np.nan],
    [7.0, 8.0, 9.0],
    [8.0, 9.0, 10.0],
    [9.0, np.nan, 11.0],
    [10.0, 11.0, 12.0]
])

# Tao nhan
y_demo = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

# Xay dung Pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
    ("randomforestclassifier",
     RandomForestClassifier(n_estimators=100, random_state=42))
])

# Huan luyen Pipeline
pipeline.fit(X_demo, y_demo)

# Du doan
y_pred = pipeline.predict(X_demo)

# Hien thi ket qua
print("\n===== BAI 2: PIPELINE =====")

print("Du lieu ban dau:")
print(X_demo)

print("\nDu lieu sau khi dien gia tri thieu:")
print(pipeline.named_steps["imputer"].transform(X_demo))

print("\nDu doan:")
print(y_pred)

print("\nPipeline da huan luyen thanh cong!")

# ==========================================
# BAI 3: CHUAN BI DU LIEU TITANIC
# ==========================================

import pandas as pd

# Doc du lieu Titanic tu URL
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)

# 1. Hien thi 5 dong dau tien
print("\n===== BAI 3: 5 DONG DAU TIEN =====")
print(df.head())

# 2. Kiem tra thong tin du lieu
print("\n===== THONG TIN DU LIEU =====")
df.info()

# 3. Tom tat thong ke
print("\n===== THONG KE DU LIEU =====")
print(df.describe())

# 4. Kiem tra gia tri khuyet thieu
print("\n===== SO LUONG GIA TRI KHUYET THIEU =====")
print(df.isnull().sum())

# Liet ke cac cot co gia tri khuyet thieu
print("\n===== CAC COT CO DU LIEU KHUYET THIEU =====")
print(df.columns[df.isnull().any()].tolist())

# ==========================================
# BAI 4: PIPELINE KET HOP GRIDSEARCHCV
# ==========================================

from sklearn.datasets import load_breast_cancer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# 1. Tai du lieu Breast Cancer
cancer = load_breast_cancer()

X_cancer = cancer.data
y_cancer = cancer.target

print("\n===== BAI 4: BREAST CANCER =====")
print("Kich thuoc X:", X_cancer.shape)
print("Kich thuoc y:", y_cancer.shape)

# 2. Xay dung Pipeline
pipeline_cancer = Pipeline([
    ("scaler", StandardScaler()),
    ("randomforestclassifier",
     RandomForestClassifier(random_state=42))
])

# 3. Khai bao cac tham so can tim
param_grid = {
    "randomforestclassifier__n_estimators": [50, 100, 200],
    "randomforestclassifier__max_depth": [None, 10, 20]
}

# 4. Khoi tao GridSearchCV
grid_search = GridSearchCV(
    estimator=pipeline_cancer,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

# 5. Huấn luyện va tim tham so tot nhat
grid_search.fit(X_cancer, y_cancer)

# 6. Hien thi ket qua
print("\n===== KET QUA GRIDSEARCHCV =====")

print("Tham so tot nhat:")
print(grid_search.best_params_)

print("\nDo chinh xac tot nhat:")
print(round(grid_search.best_score_, 4))
