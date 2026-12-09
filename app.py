"""Interactive red-wine quality portfolio: descriptive analysis and honest model evaluation."""
import io
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report, roc_curve,
                             precision_recall_curve, auc, roc_auc_score,
                             average_precision_score)
from sklearn.preprocessing import label_binarize
from sklearn.inspection import permutation_importance
from src.model import load_data, train_models, LABELS

st.set_page_config(page_title="Wine Quality Intelligence Lab", page_icon="🍷", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2rem}
[data-testid="stMetric"]{background:#fff;border:1px solid #e8e2dc;border-radius:12px;padding:14px}
h1,h2,h3{color:#42252a}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def fit():
    return train_models()

@st.cache_data
def raw_data():
    from src.model import DATA
    return pd.read_csv(DATA)

@st.cache_data
def permutation_scores(model_name):
    models, _, _, X_test, _, y_test=fit()
    result=permutation_importance(models[model_name],X_test,y_test,
                                  scoring="f1_macro",n_repeats=3,random_state=42,n_jobs=1)
    return pd.DataFrame({"Feature":X_test.columns,
                         "Mean impact":result.importances_mean,
                         "Std":result.importances_std}).sort_values("Mean impact")

raw=raw_data()
df=load_data()
models, metrics, X_train, X_test, y_train, y_test=fit()
features=list(X_train.columns)
rf=models["Random Forest"]
df=df.copy()
df["Quality class"]=df["quality"].apply(lambda v:"Low" if v<=4 else "Medium" if v<=6 else "High")

st.title("🍷 Wine Quality Intelligence Lab")
st.caption("Explore chemical measurements, compare classification models and inspect model failures. Educational portfolio, not a commercial quality-control system.")
m1,m2,m3,m4=st.columns(4)
m1.metric("Original samples",f"{len(raw):,}")
m2.metric("Unique samples",f"{len(df):,}")
m3.metric("Measurements",len(features))
m4.metric("Random Forest test accuracy",f"{metrics.loc[metrics.Model=='Random Forest','Accuracy'].iloc[0]:.2%}")
st.caption("Exact duplicates removed before stratified train/test splitting. Data describe red wines only; results do not establish chemical causality.")

tabs=st.tabs(["📋 Data audit","📊 Explore relationships","🏆 Model comparison","🔬 Explain & diagnose","🧪 Prediction sandbox","📝 Project report"])

with tabs[0]:
    st.subheader("Data audit & target imbalance")
    a,b,c,d=st.columns(4)
    a.metric("Duplicate rows removed",len(raw)-len(df))
    b.metric("Missing cells",int(raw.isna().sum().sum()))
    c.metric("Distinct quality scores",int(raw.quality.nunique()))
    d.metric("Target classes",len(LABELS))
    c1,c2=st.columns([1,1])
    with c1:
        st.markdown("**Raw score distribution**")
        counts=raw.quality.value_counts().sort_index().rename_axis("Quality score").reset_index(name="Samples")
        st.bar_chart(counts.set_index("Quality score"))
    with c2:
        st.markdown("**Three-class distribution after deduplication**")
        share=df["Quality class"].value_counts().reindex(LABELS).fillna(0)
        st.bar_chart(share)
        st.dataframe(pd.DataFrame({"Samples":share.astype(int),
                                   "Share (%)":(share/len(df)*100).round(2)}),
                     use_container_width=True)
    st.info("Class imbalance: Medium is more common than Low and High. Overall accuracy can hide poor recall for rare classes.")
    with st.expander("Inspect data and summary statistics"):
        st.dataframe(raw.head(20),use_container_width=True)
        st.dataframe(df[features+["quality"]].describe().T,use_container_width=True)
        st.download_button("Download deduplicated CSV",df.drop(columns="Quality class").to_csv(index=False).encode(),
                           "wine_clean.csv","text/csv")

with tabs[1]:
    st.subheader("Exploratory analysis studio")
    col1,col2,col3=st.columns(3)
    x=col1.selectbox("X feature",features,index=features.index("alcohol"))
    y=col2.selectbox("Y feature",features,index=features.index("volatile acidity"))
    display_class=col3.checkbox("Color by quality class",value=True)
    a,b=st.columns(2)
    with a:
        fig,ax=plt.subplots(figsize=(7,4))
        sns.histplot(data=df,x=x,hue="Quality class" if display_class else None,
                     hue_order=LABELS if display_class else None,bins=25,ax=ax,element="step")
        ax.set_title(f"Distribution of {x}")
        st.pyplot(fig);plt.close(fig)
    with b:
        fig,ax=plt.subplots(figsize=(7,4))
        sns.scatterplot(data=df.sample(min(700,len(df)),random_state=42),
                        x=x,y=y,hue="Quality class" if display_class else None,
                        hue_order=LABELS if display_class else None,alpha=.65,ax=ax)
        ax.set_title("Feature relationship (sampled display)")
        st.pyplot(fig);plt.close(fig)
    st.subheader("Correlation explorer")
    corr=df[features+["quality"]].corr(numeric_only=True)
    a,b=st.columns([1.4,1])
    with a:
        fig,ax=plt.subplots(figsize=(11,8))
        sns.heatmap(corr,cmap="coolwarm",center=0,ax=ax)
        st.pyplot(fig);plt.close(fig)
    with b:
        st.markdown("**Associations with original quality score**")
        st.dataframe(corr["quality"].drop("quality").sort_values(ascending=False).rename("Pearson r"),
                     use_container_width=True)
    st.caption("Pearson correlation is a linear association, not evidence that adjusting a chemical measurement will change wine quality.")

with tabs[2]:
    st.subheader("Reproducible holdout evaluation")
    st.write("All models share the same 80/20 stratified split (random seed 42). StandardScaler is inside the Logistic Regression pipeline only.")
    st.dataframe(metrics.style.format({"Accuracy":"{:.2%}","Macro F1":"{:.2%}","Balanced accuracy":"{:.2%}"}),
                 use_container_width=True,hide_index=True)
    name=st.selectbox("Inspect model",list(models),key="eval_model")
    model=models[name]
    pred=model.predict(X_test)
    left,right=st.columns(2)
    with left:
        fig,ax=plt.subplots(figsize=(6,4))
        sns.heatmap(confusion_matrix(y_test,pred,labels=LABELS),
                    annot=True,fmt="d",cmap="Blues",xticklabels=LABELS,yticklabels=LABELS,ax=ax)
        ax.set(xlabel="Predicted",ylabel="Actual",title="Confusion matrix")
        st.pyplot(fig);plt.close(fig)
    with right:
        report=classification_report(y_test,pred,labels=LABELS,output_dict=True,zero_division=0)
        per_class=pd.DataFrame(report).T.loc[LABELS,["precision","recall","f1-score","support"]]
        st.markdown("**Per-class metrics**")
        st.dataframe(per_class.style.format({"precision":"{:.2%}","recall":"{:.2%}","f1-score":"{:.2%}","support":"{:.0f}"}),
                     use_container_width=True)
        st.info("Macro F1 weights each class equally. Use it alongside accuracy to detect minority-class failures.")
    st.subheader("One-vs-rest ROC and precision–recall curves")
    probability=model.predict_proba(X_test)
    columns=list(model.classes_)
    figure1,ax1=plt.subplots(figsize=(6,4))
    figure2,ax2=plt.subplots(figsize=(6,4))
    for label in LABELS:
        truth=(y_test.to_numpy()==label).astype(int)
        prob=probability[:,columns.index(label)]
        fpr,tpr,_=roc_curve(truth,prob)
        precision,recall,_=precision_recall_curve(truth,prob)
        ax1.plot(fpr,tpr,label=f"{label}: AUC {auc(fpr,tpr):.2f}")
        ax2.plot(recall,precision,label=f"{label}: AP {average_precision_score(truth,prob):.2f}")
    ax1.plot([0,1],[0,1],"k--",alpha=.4)
    ax1.set(xlabel="False positive rate",ylabel="True positive rate",title="ROC curves")
    ax2.set(xlabel="Recall",ylabel="Precision",title="Precision–recall curves")
    ax1.legend();ax2.legend()
    left,right=st.columns(2)
    with left:st.pyplot(figure1)
    with right:st.pyplot(figure2)
    plt.close(figure1);plt.close(figure2)
    st.caption("All metrics are from one untouched test split. ROC-AUC and average precision are diagnostic, not proof of real-world generalization.")

with tabs[3]:
    st.subheader("Explainability & error analysis")
    mode=st.selectbox("Model to inspect",list(models),index=2,key="explain_model")
    st.markdown("**Permutation importance on the holdout set (Macro F1)**")
    st.write("Each feature is shuffled while other features are retained. The average reduction in Macro F1 indicates how strongly the trained model relies on that feature; it is not a causal effect.")
    importance=permutation_scores(mode)
    st.bar_chart(importance.set_index("Feature")["Mean impact"])
    st.dataframe(importance.sort_values("Mean impact",ascending=False),hide_index=True,use_container_width=True)
    if mode=="Random Forest":
        with st.expander("Compare with Random Forest impurity-based importance"):
            st.bar_chart(pd.Series(rf.feature_importances_,index=features).sort_values())
            st.caption("Impurity importance may favor some feature types; permutation importance offers a different, model-dependent check.")
    st.subheader("Error explorer")
    p=models[mode].predict(X_test)
    probs=models[mode].predict_proba(X_test)
    confidence=probs.max(axis=1)
    errors=X_test.copy()
    errors["Actual"]=y_test.to_numpy()
    errors["Predicted"]=p
    errors["Confidence"]=confidence
    errors["Correct"]=errors["Actual"]==errors["Predicted"]
    wrong=errors.loc[~errors.Correct].sort_values("Confidence",ascending=False)
    a,b,c=st.columns(3)
    a.metric("Test observations",len(errors))
    b.metric("Incorrect predictions",len(wrong))
    c.metric("Error rate",f"{len(wrong)/len(errors):.2%}")
    actual=st.multiselect("Filter errors by actual class",LABELS,default=LABELS)
    st.dataframe(wrong[wrong.Actual.isin(actual)].head(100),use_container_width=True)
    st.download_button("Download misclassified samples",wrong.to_csv(index=False).encode(),
                       "wine_errors.csv","text/csv")
    st.warning("High prediction confidence does not imply probability calibration. No formal SHAP, probability-calibration or external validation claims are made here.")

with tabs[4]:
    st.subheader("Interactive prediction & what-if comparison")
    st.write("Adjust the 11 measured properties and compare model estimates. Inputs are limited to observed training ranges; that does not guarantee the combination is scientifically realistic.")
    with st.form("wine_sample"):
        cells=st.columns(3)
        values={}
        for i,feature in enumerate(features):
            values[feature]=cells[i%3].number_input(feature,
                         min_value=float(X_train[feature].min()),
                         max_value=float(X_train[feature].max()),
                         value=float(X_train[feature].median()),format="%.4f")
        selected=st.selectbox("Prediction model",list(models),index=2)
        submitted=st.form_submit_button("Analyze this wine")
    if submitted:
        sample=pd.DataFrame([values],columns=features)
        model=models[selected]
        predicted=model.predict(sample)[0]
        probs=pd.Series(model.predict_proba(sample)[0],index=model.classes_).reindex(LABELS)
        st.session_state["last_wine_prediction"]={"sample":sample,"pred":predicted,"probs":probs,"model":selected}
    saved=st.session_state.get("last_wine_prediction")
    if saved:
        st.metric("Predicted quality class",saved["pred"])
        st.caption("Estimated scores from "+saved["model"])
        st.bar_chart(saved["probs"])
        st.dataframe(saved["sample"],hide_index=True,use_container_width=True)
        st.download_button("Download prediction inputs",saved["sample"].to_csv(index=False).encode(),
                           "wine_prediction_input.csv","text/csv")
    st.caption("Quality classes: Low ≤4; Medium 5–6; High ≥7. Predictions are correlational, not laboratory certifications or causal what-if effects.")

with tabs[5]:
    st.subheader("Portfolio case study & reproducibility")
    st.markdown("""
    **Business framing:** Can common physicochemical measurements help categorize red-wine quality and reveal patterns worth investigating?

    **Workflow:** UCI red-wine data → duplicate checks → stratified holdout split → standardization for Logistic Regression → train three classifiers → accuracy / Macro F1 / balanced accuracy → errors and feature reliance → user-facing analysis.

    **Data integrity:** 1,599 source records, 240 exact duplicates removed, 1,359 records modeled. No synthetic records are created.

    **Important caveats:** This is an imbalanced three-class prediction problem. Original coursework and current deduplicated evaluation differ. The present application does not claim external validation, causal effects, well-calibrated probabilities, or production readiness.

    **What the project demonstrates:** Python, Pandas, exploratory analysis, data quality, model comparison, honest classification metrics, model explanation, error analysis, and Streamlit delivery.
    """)
    st.markdown("**Download current model comparison**")
    st.download_button("Download evaluation CSV",metrics.to_csv(index=False).encode(),
                       "wine_model_evaluation.csv","text/csv")
    st.markdown("[View source on GitHub](https://github.com/ChrisWu-666/wine-quality-analysis)")
