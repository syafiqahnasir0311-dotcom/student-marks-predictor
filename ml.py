import streamlit as st
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title= 'Students Marks Predictor', page_icon= '🏫', layout='centered')

st.title('👩🏻‍🎓 Student Marks Predictor 👨🏻‍🎓')
st.write('Enter The Number Of Hour Studied 🕰 (1-10) And **Click Predict** To See The Prediction of Mark')

# Load the model

def load_model(model):
    with open(model,'rb') as f:
        slr = pickle.load(f)
    return slr

try:
    model = load_model('slr (1).pkl')
except Exception as e:
    st.error('Your Pickle File Not Found')
    st.exception('Failed To Load The Model : ',e)
    st.stop()

hrs = st.number_input('Hours Studied',
                      min_value=1.0,
                      max_value=10.0,
                      value=5.0,
                      step=1.0,
                      format='%.1f'
                      )

if st.button('Predict'):
    try:
        X = np.array([[hrs]])
        predictions = model.predict(X)
        predictions = predictions[0]
        # use [] to get actual value rather than array
        # e.g want to get 86.8 rather than [86.8]
        st.success(f'💯 Predicted Marks : {predictions:.1f}')
        st.write('‼️Note : This Is ML Model Prediction **Result May Vary**')
    except Exception as e:
        st.error(f'Prediction Failed : {e}')
        
        