import pandas as pd
import numpy as np
from types import ModuleType
from typing import Literal
import plotly.express as px
from utils import new_line, short_list
from recipe import record_step

# Recommend Ordinal Encoding when One Hot Encoding would create more new columns than this
ONE_HOT_MAX_PER_FEATURE = 10
ONE_HOT_MAX_TOTAL = 20

def handle_categorical_data(st: ModuleType, df: pd.DataFrame) -> None:
    # st: the streamlit module itself, passed in by app.py

    # Encoding
    new_line()
    st.markdown("### Handling Categorical Data", unsafe_allow_html=True)
    new_line()
    with st.expander("Show Encoding"):
        new_line()

        # Explain Encoding
        exp_enc = st.checkbox("Explain Encoding", value=False, key='exp_enc')
        if exp_enc:
            col1, col2 = st.columns([0.8, 1])
            with col1:
                st.markdown("<h6 align='center'>Ordinal Encoding</h6>", unsafe_allow_html=True)
                cola, colb = st.columns(2)
                with cola:
                    st.write("Before Encoding")
                    st.dataframe(pd.DataFrame(np.array(['a', 'b', 'c', 'b', 'a'])), width=120, height=200)
                with colb:
                    st.write("After Encoding")
                    st.dataframe(pd.DataFrame(np.array([0, 1, 2, 1, 0])), width=120, height=200)

            with col2:
                st.markdown("<h6 align='center'>One Hot Encoding</h6>", unsafe_allow_html=True)
                cola, colb = st.columns([0.7, 1])
                with cola:
                    st.write("Before Encoding")
                    st.dataframe(pd.DataFrame(np.array(['a', 'b', 'c', 'b', 'a'])), width=150, height=200)
                with colb:
                    st.write("After Encoding")
                    st.dataframe(pd.DataFrame(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]])), width=200, height=200)

            col1, col2, col3 = st.columns([0.5, 1, 0.5])
            with col2:
                new_line()
                st.markdown("<h6 align='center'>Count Frequency Encoding</h6>", unsafe_allow_html=True)
                cola, colb = st.columns([0.8, 1])
                with cola:
                    st.write("Before Encoding")
                    st.dataframe(pd.DataFrame(np.array(['a', 'b', 'c', 'b', 'a'])), width=150, height=200)
                with colb:
                    st.write("After Encoding")
                    st.dataframe(pd.DataFrame(np.array([0.4, 0.4, 0.2, 0.4, 0.4])), width=200, height=200)

            new_line()

        # Show Categorical Features
        show_cat = st.checkbox("Show Categorical Features", value=False, key='show_cat')
        if show_cat:
            col1, col2 = st.columns(2)
            col1.dataframe(df.select_dtypes(include=[object]), height=250, use_container_width=True)
            if len(df.select_dtypes(include=[object]).columns.tolist()) >= 1:
                tmp = df.select_dtypes(include=[object])
                # Build the Series explicitly: apply() returns a DataFrame when every column has the same number of unique values
                tmp = pd.Series({col: tmp[col].unique() for col in tmp.columns})
                tmp = tmp.to_frame()
                tmp.columns = ['Unique Values']
                col2.dataframe(tmp, height=250, use_container_width=True)

        # Further Analysis
        further_analysis = st.checkbox("Further Analysis", value=False, key='further_analysis')
        if further_analysis:
            col1, col2 = st.columns([0.5, 1])
            with col1:
                new_line()
                st.markdown("<h6 align='left'> Number of Unique Values</h6>", unsafe_allow_html=True)
                unique_values = pd.DataFrame(df.select_dtypes(include=[object]).nunique())
                unique_values.columns = ['# Unique Values']
                unique_values = unique_values.sort_values(by='# Unique Values', ascending=False)
                st.dataframe(unique_values, width=200, height=300)

            with col2:
                new_line()
                st.markdown("<h6 align='center'> Plot for the Count of Unique Values </h6>", unsafe_allow_html=True)
                unique_values = pd.DataFrame(df.select_dtypes(include=[object]).nunique())
                unique_values.columns = ['# Unique Values']
                unique_values = unique_values.sort_values(by='# Unique Values', ascending=False)
                unique_values['Feature'] = unique_values.index
                fig = px.bar(unique_values, x='Feature', y='# Unique Values', color='# Unique Values', height=350)
                st.plotly_chart(fig, use_container_width=True)

        # Input for encoding
        col1, col2 = st.columns(2)
        with col1:
            enc_feat = st.multiselect("Select Features", df.select_dtypes(include=[object]).columns.tolist(), key='encoding_feat', help="Select the categorical features to encode.")
        with col2:
            encoding = st.selectbox("Select Encoding", ["Select", "Ordinal Encoding", "One Hot Encoding", "Count Frequency Encoding"], key='encoding', help="Select the encoding method.")

        # Recommendation: One Hot Encoding of features with many categories creates many columns
        if enc_feat and encoding == "One Hot Encoding":
            new_cols = {feat: max(df[feat].nunique() - 1, 0) for feat in enc_feat}   # first category is dropped
            total = sum(new_cols.values())
            if total > ONE_HOT_MAX_TOTAL or max(new_cols.values()) > ONE_HOT_MAX_PER_FEATURE:
                if len(enc_feat) == 1:
                    st.info(f"**Recommendation:** One Hot Encoding will create **{total}** new columns for **`{enc_feat[0]}`**. "
                            "For features with many categories, **Ordinal Encoding** is recommended instead: it keeps one column per "
                            "feature and works well with the tree-based models FLAML mostly uses.")
                else:
                    # One overall recommendation for several features
                    many = [feat for feat, n in sorted(new_cols.items(), key=lambda kv: -kv[1]) if n > ONE_HOT_MAX_PER_FEATURE] or enc_feat
                    st.info(f"**Recommendation:** for these **{len(enc_feat)}** features, **Ordinal Encoding** is recommended overall. "
                            f"One Hot Encoding would create **{total}** new columns, mostly from {short_list(many)} (many categories). "
                            "Ordinal Encoding keeps one column per feature and works well with the tree-based models FLAML mostly uses.")

        if enc_feat and encoding != "Select":
            new_line()
            col1, col2, col3 = st.columns([1, 0.5, 1])
            if col2.button("Apply", key='encoding_apply', use_container_width=True, help="Click to apply encoding."):
                # Perform encoding based on the selected method
                apply_encoding(df, enc_feat, encoding, st)

        # Message from an encoding that reran the page (One Hot Encoding)
        if 'encoding_message' in st.session_state:
            st.success(st.session_state.pop('encoding_message'))

        # Show DataFrame Button
        col1, col2, col3 = st.columns([0.15, 1, 0.15])
        col2.divider()
        col1, col2, col3 = st.columns([1, 0.7, 1])
        with col2:
            show_df = st.button("Show DataFrame", key="cat_show_df", help="Click to show the DataFrame.")
        if show_df:
            st.dataframe(df, use_container_width=True)

def apply_encoding(df: pd.DataFrame, features: list[str],
                   method: Literal["Ordinal Encoding", "One Hot Encoding", "Count Frequency Encoding"], st: ModuleType) -> None:
    if method == "Ordinal Encoding":
        from sklearn.preprocessing import OrdinalEncoder
        encoder = OrdinalEncoder()
        df[features] = encoder.fit_transform(df[features])
        record_step({"op": "ordinal", "label": f"Ordinal encoded {list(features)}",
                     "mappings": {f: {c: i for i, c in enumerate(cats) if not pd.isna(c)} for f, cats in zip(features, encoder.categories_)}})
        st.success(f"The Categories of the features **`{features}`** have been encoded using Ordinal Encoding.")
        
    elif method == "One Hot Encoding":
        # Build the encoded DataFrame in one step: adding many dummy columns one by one fragments it
        # (pandas PerformanceWarning). Then rerun so every section of the page uses the new DataFrame
        dummies = pd.get_dummies(df[features], columns=features, drop_first=True)
        # Record each feature's categories and which dummy column stands for which category (the first one is dropped)
        one_hot = {}
        for f in features:
            categories = {str(c) for c in df[f].dropna().unique()}
            one_hot[f] = (categories, [(d, d[len(f) + 1:]) for d in dummies.columns
                                       if d.startswith(f"{f}_") and d[len(f) + 1:] in categories])
        record_step({"op": "one_hot", "columns": one_hot, "label": f"One Hot encoded {list(features)}"})
        st.session_state['df'] = pd.concat([df.drop(columns=features), dummies], axis=1)
        st.session_state['encoding_message'] = f"The Categories of the features **`{features}`** have been encoded using One Hot Encoding."
        st.rerun()

    elif method == "Count Frequency Encoding":
        mappings = {}
        for feature in features:
            freq = df[feature].value_counts() / len(df)
            df[feature] = df[feature].map(freq)
            mappings[feature] = freq.to_dict()
        record_step({"op": "count_frequency", "mappings": mappings, "label": f"Count Frequency encoded {list(features)}"})
        st.success(f"The Categories of the features **`{features}`** have been encoded using Count Frequency Encoding.")
