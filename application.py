from flask import Flask,render_template,request
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


application=Flask(__name__)
app=application

reg_model=pickle.load(open("regression.pkl",'rb'))
scaler=pickle.load(open("scaler.pkl",'rb'))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict",methods=['GET','POST'])
def predict_data():
    if request.method=='GET':
        return render_template("home.html")
    else: 
        temp = float(request.form["Temperature"])
        rh = float(request.form["RH"])
        ws = float(request.form["Ws"])
        rain=float(request.form["Rain"])
        ffmc=float(request.form['FFMC'])
        dmc=float(request.form['DMC'])
        isi=float(request.form['ISI'])
        classes=int(request.form['CLASSES'])
        data = np.array([[temp, rh, ws, rain, ffmc, dmc, isi,classes]])
        data = scaler.transform(data)
        pred=reg_model.predict(data)
        return render_template("home.html", value=pred[0])
    

if __name__=="__main__":
   app.run(host="0.0.0.0", port=5001,debug=True)