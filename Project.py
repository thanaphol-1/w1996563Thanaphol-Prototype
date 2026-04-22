import pandas as pd
import numpy as np
import math
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from sklearn.model_selection import cross_val_score
from sklearn import metrics
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.model_selection import KFold
from scipy import stats
from scipy.stats import norm, skew
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
from sklearn.feature_selection import SelectFromModel
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import SMOTE
from sklearn.impute import KNNImputer


# 'r' before the string tells Python to ignore the backslashes
df = pd.read_csv(r"C:\Users\asjfj\OneDrive\Documents\GitHub\w1996563Thanaphol-Prototype\2018_Financial_Data.csv")

# This will show you the first 5 rows to make sure it worked
print(df.head())

#Drop any with 0 info
df.dropna(how='all', inplace=True)
print(df.head())

print(df.info())
df.describe(include = 'all')

sns.countplot(df, x = "Class")
plt.show()

# Distirbution of "Sector" column
order = df['Sector'].value_counts().index
plt.figure(figsize = (15, 6))
sns.countplot(df, y = "Sector", order = order);

sectors = df["Sector"].unique()


for sector in sectors:
    sectors = df["Sector"].unique()
n_sectors = len(sectors)
cols = 2 
rows = math.ceil(n_sectors / cols)

# Create a large figure to hold all subplots
fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 5))
axes = axes.flatten() 

for i, sector in enumerate(sectors):
    sector_df = df[df["Sector"] == sector]
    
    ninety_fifth = sector_df['2019 PRICE VAR [%]'].quantile(.99)
    fifth = sector_df['2019 PRICE VAR [%]'].quantile(.01)
    
    # Plot on the specific axis
    axes[i].plot(sector_df['2019 PRICE VAR [%]'].values)
    axes[i].axhline(y=ninety_fifth, color='r', linestyle='-')
    axes[i].axhline(y=fifth, color='r', linestyle='-')
    axes[i].set_title(sector.upper(), fontsize=15)

# Remove any empty subplots if n_sectors is odd
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

#targeting a sector since we just want to focus on one sector,  I am going to try to get other sectors to see how well the models would do against other sectors. 
plt.tight_layout()
plt.show() # This shows everything at once
target_sector = 'Technology' 
print(f"\n--- Building Model for Sector: {target_sector} ---")

# Filter the dataframe for only that sector
sector_df = df[df["Sector"] == target_sector].copy()

#Clearing and cleaning data  (Removing the top/bottom 1% makes the average prediction more reliable also removed top/bottom 1% for consistent financial patterns)
upper_limit = sector_df['2019 PRICE VAR [%]'].quantile(0.99)
lower_limit = sector_df['2019 PRICE VAR [%]'].quantile(0.01)

# Filter the data to keep only what is between the red lines
sector_df = sector_df[(sector_df['2019 PRICE VAR [%]'] <= upper_limit) & 
                      (sector_df['2019 PRICE VAR [%]'] >= lower_limit)]

print(f"Outliers removed. New dataset size for {target_sector}: {len(sector_df)}")

#data cleaning Sector Specific) ---
# Fill missing values with the median of THIS sector
cols_to_remove = ['Sector', 'operatingProfitMargin', 'Class', '2019 PRICE VAR [%]', 'Unnamed: 0']

# We only keep numeric columns and drop the ones in our remove list
cols_to_remove = ['Sector', 'operatingProfitMargin', 'Class', '2019 PRICE VAR [%]', 'Unnamed: 0']

X_raw = sector_df.select_dtypes(include=[np.number])
X_raw = X_raw.drop(columns=[c for c in cols_to_remove if c in X_raw.columns])

# Running KNN
print("Imputing missing values using KNN...")
s1_imputer = KNNImputer(n_neighbors=5)

# We use set_output to keep the data as a DataFrame automatically
# This prevents the "Shape mismatch" error you are seeing
s1_imputer.set_output(transform="pandas")
X_sector = s1_imputer.fit_transform(X_raw)

# Get the target
y_sector = sector_df['Class'].values

print(f"Imputation complete. Data shape: {X_sector.shape}")

#tripple split
if len(X_sector) < 50:
    print(f"Not enough data in {target_sector} to train a reliable model.")
else:
    # First split: 80% Training, 20% Temp
    X_train_s, X_temp, y_train_s, y_temp = train_test_split(
        X_sector, y_sector, test_size=0.20, random_state=42
    )

    # Second split: 10% Val, 10% Test
    X_val_s, X_test_s, y_val_s, y_test_s = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    print(f"\nData Split for {target_sector}:")
    print(f"Train: {len(X_train_s)} | Val: {len(X_val_s)} | Test: {len(X_test_s)}")

# Multimodel compare
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
    }

    # Dictionary to store all metrics for comparison
    all_metrics = {}

    print("\n--- Evaluating Models on Validation Set ---")
    print(f"{'Model':<20} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10}")
    print("-" * 60)
    

    for name, model in models.items():
        # Train on Training Set
        model.fit(X_train_s, y_train_s)
        
        # Predict on Validation Set
        preds = model.predict(X_val_s)
        
        # Calculate the metrics
        acc = accuracy_score(y_val_s, preds)
        prec = precision_score(y_val_s, preds)
        rec = recall_score(y_val_s, preds)
        
        # Store results
        all_metrics[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec}
        
        print(f"{name:<20} | {acc:<10.2%} | {prec:<10.2%} | {rec:<10.2%}")

    # Identify the best model based on accuracy
    best_model_name = max(all_metrics, key=lambda x: all_metrics[x]['Accuracy'])
    best_model = models[best_model_name]

    print("\n" + "="*45)
    print(f"THE MOST EFFECTIVE MODEL IS: {best_model_name}")
    print("="*45)

    #Visualize the model
    # Prepare data for plotting
    comparison_df = pd.DataFrame(all_metrics).T
    comparison_df.plot(kind='bar', figsize=(12, 6), color=['#3498db', '#e74c3c', '#2ecc71'])
    plt.title('Comparison of Model Performance (Validation Set)')
    plt.ylabel('Score')
    plt.xticks(rotation=0)
    plt.ylim(0, 1.1)
    plt.legend(loc='lower right')
    
    #adding percentages
    for i in range(len(comparison_df)):
        for j, val in enumerate(comparison_df.iloc[i]):
            plt.text(i + (j-1)*0.2, val + 0.02, f"{val:.1%}", ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.show()

    # Final evaluation on which model is the best
    final_preds = best_model.predict(X_test_s)
    print(f"\nFINAL TEST RESULTS FOR {best_model_name.upper()}:")
    print(f"Final Accuracy:  {accuracy_score(y_test_s, final_preds):.2%}")
    print(f"Final Precision: {precision_score(y_test_s, final_preds):.2%}")
    print(f"Final Recall:    {recall_score(y_test_s, final_preds):.2%}")
    
