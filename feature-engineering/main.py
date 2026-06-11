import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import OneHotEncoder, StandardScaler, KBinsDiscretizer , LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from collections import Counter
from sklearn.ensemble import RandomForestClassifier

X, y = make_classification(n_samples=1000, n_features=15, n_informative=10, n_redundant=2,n_clusters_per_class=1, weights=[0.9], flip_y=0, random_state=42)

df = pd.DataFrame(X, columns=[f'Fitur_{i}' for i in range(1, 16)])
df['Target'] = y

# Misalkan kita punya beberapa fitur kategorikal (simulasi fitur kategorikal)
df['Fitur_12'] = np.random.choice(['A', 'B', 'C'], size=1000)
df['Fitur_13'] = np.random.choice(['X', 'Y', 'Z'], size=1000)

X = df.drop('Target', axis=1)
y = df['Target']

# Feature Selection dengan Embedded Methods

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

X_integer = X.drop(['Fitur_12', 'Fitur_13'], axis=1)
X_categorical = X[['Fitur_12', 'Fitur_13']]
rf_model.fit(X_integer, y)

# Mendapatkan fitur paling penting
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

# Menentukan treshold
treshold = 0.05
important_features = [i for i in range(len(importances)) if importances[i] >= treshold]

important_features = X_integer.columns[important_features]

# Memindahkan fitur penting ke variabel baru
X_important = X_integer[important_features]  # Hanya fitur penting dari data pelatihan

X_Selected = pd.concat([X_important, X_categorical], axis=1)

label_encoder = LabelEncoder()

X_Selected['Fitur_12'] = label_encoder.fit_transform(X_Selected['Fitur_12'])
X_Selected['Fitur_13'] = label_encoder.fit_transform(X_Selected['Fitur_13'])

numeric_columns = X_Selected.select_dtypes(include=['int64', 'float64'])
numeric_columns = numeric_columns.drop(['Fitur_12', 'Fitur_13'], axis=1)

X_cleaned = X_important.copy()

for col in numeric_columns:
    # Melihat outlier dengan IQR (Interquartile Range)
    Q1 = X_important[col].quantile(0.25)
    Q3 = X_important[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Identifikasi outlier
    outliers = X_cleaned[(X_cleaned[col] < lower_bound) | (X_cleaned[col] > upper_bound)]

    # Menghapus outlier dari DataFrame
    X_cleaned = X_cleaned.drop(outliers.index)
    y = y.drop(outliers.index)

# Inisialisasi SMOTE
smote = SMOTE(random_state=42)

# 3. Melakukan oversampling pada dataset
X_resampled, y_resampled = smote.fit_resample(X_cleaned, y)

# Menampilkan distribusi kelas setelah SMOTE
print("Distribusi kelas setelah SMOTE:", Counter(y_resampled))

# Mengubah hasil menjadi DataFrame untuk visualisasi atau analisis lebih lanjut
X_resampled = pd.DataFrame(X_resampled)
y_resampled = pd.Series(y_resampled, name='Target')
scaler = StandardScaler()

X_resampled[important_features] = scaler.fit_transform(X_resampled[important_features])
print(X_resampled.describe(include='all'))
