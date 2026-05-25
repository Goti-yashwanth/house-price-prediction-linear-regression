import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ==========================
# PAGE SETTINGS
# ==========================

st.set_page_config(
    page_title="House Price Prediction Dashboard",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction Dashboard")

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv("Housing.csv")

# ==========================
# DATA CLEANING
# ==========================

binary_cols = [
    'mainroad',
    'guestroom',
    'basement',
    'hotwaterheating',
    'airconditioning',
    'prefarea'
]

for col in binary_cols:
    df[col] = df[col].map({
        'yes':1,
        'no':0
    })

df['furnishingstatus'] = df[
    'furnishingstatus'
].map({
    'furnished':2,
    'semi-furnished':1,
    'unfurnished':0
})

# ==========================
# FEATURES
# ==========================

X = df[[
    'area',
    'bedrooms',
    'bathrooms',
    'stories',
    'parking'
]]

y = df['price']

# ==========================
# SPLIT DATA
# ==========================

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# MODEL TRAINING
# ==========================

model=LinearRegression()

model.fit(
    X_train,
    y_train
)

predictions=model.predict(
    X_test
)

score=r2_score(
    y_test,
    predictions
)

# ==========================
# SIDEBAR INPUT
# ==========================

st.sidebar.header(
    "Enter House Details"
)

area=st.sidebar.slider(
    "Area",
    1000,
    20000,
    5000
)

bedrooms=st.sidebar.slider(
    "Bedrooms",
    1,
    10,
    3
)

bathrooms=st.sidebar.slider(
    "Bathrooms",
    1,
    10,
    2
)

stories=st.sidebar.slider(
    "Stories (Floors)",
    1,
    5,
    2
)

parking=st.sidebar.slider(
    "Parking",
    0,
    5,
    1
)

# ==========================
# PREDICTION BUTTON
# ==========================

if st.sidebar.button(
    "Predict Price"
):

    result=model.predict(
        [[
            area,
            bedrooms,
            bathrooms,
            stories,
            parking
        ]]
    )

    st.success(
        f"Predicted House Price: ₹{result[0]:,.2f}"
    )

# ==========================
# METRICS
# ==========================

col1,col2,col3=st.columns(3)

col1.metric(
    "Dataset Rows",
    len(df)
)

col2.metric(
    "Features",
    len(X.columns)
)

col3.metric(
    "Model Accuracy",
    f"{score:.2f}"
)

# ==========================
# DATASET PREVIEW
# ==========================

st.subheader(
    "Dataset Preview"
)

st.dataframe(
    df.head()
)

# ==========================
# BAR GRAPH
# ==========================

# ==========================
# NORMALIZED BAR GRAPH
# ==========================

st.subheader("Selected House Features")

input_data = pd.DataFrame({
    "Feature":[
        "Area",
        "Bedrooms",
        "Bathrooms",
        "Stories",
        "Parking"
    ],
    "Value":[
        area/20000,
        bedrooms/10,
        bathrooms/10,
        stories/5,
        parking/5
    ]
})

st.bar_chart(
    input_data.set_index("Feature")
)

# ==========================
# ==========================
# FEATURE IMPORTANCE LINE GRAPH
# ==========================

st.subheader("Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": abs(model.coef_)
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

fig, ax = plt.subplots()

ax.plot(
    importance["Feature"],
    importance["Importance"],
    marker='o'
)

plt.xticks(rotation=45)

plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Feature Importance")

st.pyplot(fig)