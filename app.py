import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import pickle

st.title('Gaussian Mixture Model (GMM) Clustering')

file = st.file_uploader('Upload Mall_Customers.csv', type=['csv'])

if file:
    df = pd.read_csv(file)
    st.dataframe(df.head())

    n_components = st.slider('Number of Clusters', 2, 10, 5)

    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
    X_scaled = StandardScaler().fit_transform(X)

    model = GaussianMixture(n_components=n_components, random_state=42)
    clusters = model.fit_predict(X_scaled)

    df['Cluster'] = clusters

    fig, ax = plt.subplots()
    ax.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'], c=df['Cluster'])
    st.pyplot(fig)

    st.download_button(
        'Download Model',
        data=pickle.dumps(model),
        file_name='gmm_model.pkl'
    )
