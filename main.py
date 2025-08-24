import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
# Generate synthetic HR data
num_employees = 200
data = {
    'EmployeeID': range(1, num_employees + 1),
    'Age': np.random.randint(20, 60, size=num_employees),
    'Department': np.random.choice(['Sales', 'Marketing', 'Engineering', 'HR', 'Finance'], size=num_employees),
    'YearsOfExperience': np.random.randint(0, 20, size=num_employees),
    'Salary': np.random.randint(40000, 120000, size=num_employees),
    'JobSatisfaction': np.random.randint(1, 6, size=num_employees), # 1-5 scale
    'Turnover': np.random.choice([0, 1], size=num_employees, p=[0.8, 0.2]) # 0 = stayed, 1 = left
}
# Introduce some missing data and inconsistencies
data['Salary'][np.random.choice(range(num_employees), size=10, replace=False)] = np.nan # Missing salaries
data['YearsOfExperience'][np.random.choice(range(num_employees), size=5, replace=False)] = 'N/A' # Inconsistent data type
data['Department'][np.random.choice(range(num_employees), size=5, replace=False)] = 'Sales & Marketing' # Inconsistent values
df = pd.DataFrame(data)
# --- 2. Data Cleaning ---
# Handle missing values
df['Salary'].fillna(df['Salary'].mean(), inplace=True)
# Handle inconsistent data types
df['YearsOfExperience'] = pd.to_numeric(df['YearsOfExperience'], errors='coerce')
df['YearsOfExperience'].fillna(df['YearsOfExperience'].mean(), inplace=True)
# Handle inconsistent values
df['Department'] = df['Department'].str.replace('Sales & Marketing', 'Sales', regex=False)
# --- 3. Analysis ---
# Analyze turnover rate by department
turnover_by_dept = df.groupby('Department')['Turnover'].mean()
# Analyze turnover rate by age group
df['AgeGroup'] = pd.cut(df['Age'], bins=[18, 30, 45, 60], labels=['Young', 'Middle-aged', 'Older'])
turnover_by_age = df.groupby('AgeGroup')['Turnover'].mean()
# --- 4. Visualization ---
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.barplot(x=turnover_by_dept.index, y=turnover_by_dept.values)
plt.title('Turnover Rate by Department')
plt.ylabel('Turnover Rate')
plt.subplot(1, 2, 2)
sns.barplot(x=turnover_by_age.index, y=turnover_by_age.values)
plt.title('Turnover Rate by Age Group')
plt.ylabel('Turnover Rate')
plt.tight_layout()
# Save the plot to a file
output_filename = 'turnover_analysis.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")