import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

df = pd.read_csv('Mall_Customers.csv')
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
X_scaled = StandardScaler().fit_transform(X)

model = GaussianMixture(n_components=5, random_state=42)
model.fit(X_scaled)

with open('gmm_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print('gmm_model.pkl created successfully')
