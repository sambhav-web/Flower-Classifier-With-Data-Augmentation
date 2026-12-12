import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
import numpy as np
model=load_model("Model.keras")

def label(img):
  img=Image.open(img).resize((224,224))
  img=np.array(img)
  img=img/255.0
  pred=model.predict(img.reshape(1,224,224,3))
  pred=np.argmax(pred)
  if pred==0:
    pred="Daisy"
  elif pred==1:
    pred="Dandelion"
  elif pred==2:
    pred="Rose"
  elif pred==3:
    pred="Sunflower"
  elif pred==4:
    pred="Tulip"
  return pred
st.title("Flower Classification")
flower=st.file_uploader("Upload the file(jpg,png,jpeg) format:")
if flower is not None:
  st.image(flower)
  result=label(flower)
  st.success(result)