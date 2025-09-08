import os
import cv2
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

IMG_SIZE = 100
UPLOAD_FOLDER = 'static/uploads'

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = load_model('models/gender_model.h5')

def predict_gender(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return "Error: Image not readable"
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))
    prediction = model.predict(img)[0][0]
    gender = "Male" if prediction > 0.5 else "Female"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    return f"{gender} ({confidence:.2f} confidence)"

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    image_path = None
    if request.method == 'POST':
        file = request.files['image']
        if file:
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(image_path)
            result = predict_gender(image_path)
    return render_template('index.html', result=result, image_path=image_path)

if __name__ == '__main__':
    app.run(debug=True)