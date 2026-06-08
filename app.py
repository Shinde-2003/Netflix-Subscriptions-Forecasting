from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression
from datetime import datetime

app = Flask(__name__)

data = pd.read_csv('models/Netflix-Subscriptions.csv')
data['Time Period'] = pd.to_datetime(data['Time Period'])

X = data['Time Period'].apply(lambda x: x.timestamp()).values.reshape(-1, 1)
y = data['Subscribers'].values
model = LinearRegression()
model.fit(X, y)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/forecast', methods=['POST'])
def forecast():
    # Get input date from the form
    input_date = request.form['date']
    input_date = datetime.strptime(input_date, '%Y-%m-%d')

    input_timestamp = input_date.timestamp()
    prediction = model.predict([[input_timestamp]])

    return render_template('forecasting.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
