import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import pickle
import tensorflow as tf

st.title("Customer Churn Prediction")

#load the model
model = tf.keras.models.load_model('model.h5', compile=False)


##load encoder and scaler

with open('label_geo.pkl','rb') as file :
    label_encoder_geo = pickle.load(file)

with open('gender.pkl','rb') as file :
    label_encoder_gender = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)
    
#input fields

credit_score = st.number_input('credit_score',min_value=300, max_value=900, value=600)
age = st.slider('age', min_value=18, max_value=100)
tenure = st.slider('tenure', min_value=0, max_value=10,value=2)
balance = st.number_input('balance', min_value=0, value=0)
num_of_products = st.number_input('num_of_products', min_value=1, max_value=4, value=1)
has_cr_card = st.selectbox('has_cr_card', options=[0,1])
is_active_member = st.selectbox('is_active_member', options=[0,1])
estimated_salary = st.number_input('estimated_salary', min_value=0, value=10000)
Gender = st.selectbox('Gender',label_encoder_gender.classes_)
geography = st.selectbox('geography', label_encoder_geo.categories_[0])

# create input df

input_data =pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender':[label_encoder_gender.transform([Gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary],
    
})

geography_encoded = label_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(geography_encoded, columns=label_encoder_geo.get_feature_names_out(['Geography']))

input_df = pd.concat([input_data.reset_index(drop=True),geo_encoded_df],axis=1)

input_scaled = scaler.transform(input_df)

prediction = model.predict(input_scaled)
prediction_prob = prediction[0][0]

st.write(f"Churn Probability: {prediction_prob:.2f}")

if(prediction_prob >0.5):
    st.write("customer is likely to churn")
else :
    st.write("the customer is not likely to churn")
