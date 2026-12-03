import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from src.model import load_data, train_models, LABELS

st.set_page_config(page_title='Red Wine Quality Lab', layout='wide')
st.title('Red Wine Quality Lab')
st.caption('Exploratory data analysis and supervised classification | Portfolio adaptation of a group coursework project')
@st.cache_resource
def fit():
    return train_models()
df = load_data()
models, metrics, X_train, X_test, y_train, y_test = fit()
rf = models['Random Forest']
a,b,c = st.columns(3)
a.metric('Unique records',len(df)); b.metric('Features',11); c.metric('RF test accuracy',f"{metrics.loc[metrics.Model=='Random Forest','Accuracy'].iloc[0]:.1%}")
eda, evaluation, prediction = st.tabs(['Explore data','Model evaluation','Predict quality'])
with eda:
    st.subheader('Quality distribution')
    st.bar_chart(df.quality.value_counts().sort_index())
    st.subheader('Feature correlations with quality')
    st.bar_chart(df.corr()['quality'].drop('quality').sort_values())
    feature = st.selectbox('Explore a feature', X_train.columns)
    fig, ax = plt.subplots(); sns.boxplot(data=df,x='quality',y=feature,ax=ax); st.pyplot(fig); plt.close(fig)
    st.dataframe(df.describe().T)
with evaluation:
    st.write('Duplicates removed before a stratified 80/20 split. Only logistic regression uses scaling.')
    st.dataframe(metrics.style.format({k:'{:.2%}' for k in metrics.columns if k!='Model'}),hide_index=True)
    name = st.selectbox('Model',list(models))
    pred = models[name].predict(X_test)
    fig, ax = plt.subplots(); sns.heatmap(confusion_matrix(y_test,pred,labels=LABELS),annot=True,fmt='d',xticklabels=LABELS,yticklabels=LABELS,ax=ax,cmap='Blues'); ax.set(xlabel='Predicted',ylabel='Actual'); st.pyplot(fig); plt.close(fig)
    st.code(classification_report(y_test,pred,zero_division=0),language='text')
    st.subheader('Random Forest feature importance')
    st.bar_chart(pd.Series(rf.feature_importances_,index=X_train.columns).sort_values())
    st.warning('Class imbalance limits minority-class performance. Accuracy alone is insufficient.')
with prediction:
    st.write('Enter physicochemical measurements within observed training ranges. Low: 3–4; Medium: 5–6; High: 7–8 (observed scores).')
    with st.form('wine'):
        cols = st.columns(3); values = {}
        for i, f in enumerate(X_train.columns):
            values[f] = cols[i%3].number_input(f,min_value=float(X_train[f].min()),max_value=float(X_train[f].max()),value=float(X_train[f].median()),format='%.5f')
        submitted = st.form_submit_button('Predict quality')
    if submitted:
        sample = pd.DataFrame([values],columns=X_train.columns)
        st.metric('Predicted grade',rf.predict(sample)[0])
        st.bar_chart(pd.Series(rf.predict_proba(sample)[0],index=rf.classes_).reindex(LABELS))
    st.caption('Educational demonstration; probabilities are model estimates, not calibrated guarantees.')
