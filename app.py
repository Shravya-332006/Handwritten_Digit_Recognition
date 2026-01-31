import os
import cv2
import numpy as np
import base64
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, current_user, login_required
from werkzeug.security import generate_password_hash, check_password_hash
from tensorflow.keras.models import load_model
from datetime import datetime

# --- App and DB Configuration ---

# Get the absolute path to the directory where this file is
basedir = os.path.abspath(os.path.dirname(__file__))

# Create the instance folder path
instance_folder = os.path.join(basedir, 'instance')

# Create the 'instance' directory if it doesn't exist
os.makedirs(instance_folder, exist_ok=True)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_super_secret_key_12345' # Change this

# Set the database URI to an absolute path
# Notice the 'f' before the string and the {} brackets
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{os.path.join(instance_folder, "project.db")}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message_category = 'info'

# --- Load ML Model ---
# We load the model *once* when the app starts
try:
    model = load_model('mnist_cnn_model.h5')
    print("MNIST model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- Database Models ---

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(150), nullable=False)
    predictions = db.relationship('Prediction', backref='author', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    image_data = db.Column(db.Text, nullable=False) # Store as Base64
    predicted_digit = db.Column(db.Integer, nullable=False)
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Corrected Image Processing Function ---
def process_image(img_data_url):
    """
    Pre-processes a base64 image data URL to the 28x28 grayscale
    format that the MNIST model expects, ensuring the digit is centered.
    """
    try:
        # 1. Decode Base64 string
        img_string = img_data_url.split(',')[1]
        img_bytes = base64.b64decode(img_string)
        
        # 2. Convert to OpenCV image (grayscale)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img_cv = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

        # 3. Pre-process for MNIST: White digit on black background
        
        # Apply binary thresholding (digit is black on a white canvas)
        # THRESH_BINARY_INV makes the digit white (255) on a black background (0)
        _, img_thresh = cv2.threshold(img_cv, 127, 255, cv2.THRESH_BINARY_INV)

        # 4. Find the bounding box of the digit (non-zero pixels)
        coords = cv2.findNonZero(img_thresh)
        if coords is None:
            # If nothing is drawn, return None
            return None 

        x, y, w, h = cv2.boundingRect(coords)

        # 5. Crop and scale the digit
        # Add a small padding to the bounding box
        padding = 5
        x_p = max(0, x - padding)
        y_p = max(0, y - padding)
        w_p = min(img_cv.shape[1] - x_p, w + 2 * padding)
        h_p = min(img_cv.shape[0] - y_p, h + 2 * padding)
        
        # Crop the padded region
        cropped_img = img_thresh[y_p:y_p + h_p, x_p:x_p + w_p]

        # Determine the maximum dimension for uniform scaling
        max_dim = max(cropped_img.shape)
        
        # Create a square image with padding
        square_img = np.zeros((max_dim, max_dim), dtype=np.uint8)
        
        # Calculate offset to center the cropped image within the square
        x_offset = (max_dim - cropped_img.shape[1]) // 2
        y_offset = (max_dim - cropped_img.shape[0]) // 2
        
        # Place the cropped image in the center of the square
        square_img[y_offset:y_offset + cropped_img.shape[0], x_offset:x_offset + cropped_img.shape[1]] = cropped_img

        # Resize the square image to the desired 20x20 core size
        # We use INTER_AREA for downsampling (best quality)
        resized_core = cv2.resize(square_img, (20, 20), interpolation=cv2.INTER_AREA)

        # 6. Place the 20x20 digit onto a 28x28 canvas (padding 4 pixels on each side)
        final_img = np.zeros((28, 28), dtype=np.uint8)
        # Place the 20x20 image centered in the 28x28 canvas (start at 4, end at 24)
        final_img[4:24, 4:24] = resized_core
        
        # 7. Normalize and Reshape
        img_normalized = final_img.astype('float32') / 255.0
        # Reshape to (1, 28, 28, 1) for the model
        img_reshaped = img_normalized.reshape(1, 28, 28, 1)
        
        return img_reshaped
        
    except Exception as e:
        print(f"Error in process_image: {e}")
        return None

# --- Web Routes (Unchanged) ---
# ... (All other routes like index, login, signup, logout, dashboard, history are unchanged)
# ...

@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            flash('Logged in successfully!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Login Unsuccessful. Please check username and password.', 'danger')
            
    return render_template('login.html', title="Login")

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email') # <-- GET EMAIL
        password = request.form.get('password')
        password_confirm = request.form.get('password_confirm')
        
        if password != password_confirm:
            flash('Passwords do not match!', 'danger')
            return redirect(url_for('signup'))
            
        user_exists = User.query.filter_by(username=username).first()
        if user_exists:
            flash('Username already exists.', 'danger')
            return redirect(url_for('signup'))
        
        email_exists = User.query.filter_by(email=email).first() # <-- CHECK EMAIL
        if email_exists:
            flash('Email address is already in use.', 'danger')
            return redirect(url_for('signup'))
            
        new_user = User(username=username, email=email) # <-- ADD EMAIL
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        
        # --- NEW LOGIN LOGIC ---
        # Log the user in automatically
        login_user(new_user)
        flash(f'Account created successfully! Welcome, {new_user.username}.', 'success')
        return redirect(url_for('dashboard')) # <-- REDIRECT TO DASHBOARD
        
    return render_template('signup.html', title="Sign Up")

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', title="Dashboard", username=current_user.username)

@app.route('/history')
@login_required
def history():
    # Get predictions for the current user, most recent first
    predictions = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.timestamp.desc()).all()
    return render_template('history.html', title="History", predictions=predictions)

# --- API Route for Prediction ---

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if model is None:
        return jsonify({'error': 'Model is not loaded.'}), 500

    try:
        data = request.get_json()
        image_data_url = data['image']
        
        # Process the image
        processed_image = process_image(image_data_url)
        
        if processed_image is None:
            # Handle case where image is empty/blank
            return jsonify({'error': 'No digit detected in the image. Please draw a digit.'}), 400
        
        # Make prediction
        prediction = model.predict(processed_image)
        predicted_digit = int(np.argmax(prediction))
        
        # Save to history
        new_prediction = Prediction(
            image_data=image_data_url, # Store the original base64 for display
            predicted_digit=predicted_digit,
            user_id=current_user.id
        )
        db.session.add(new_prediction)
        db.session.commit()
        
        # Return result
        return jsonify({'prediction': predicted_digit})
        
    except Exception as e:
        print(f"Error in /predict: {e}")
        return jsonify({'error': str(e)}), 500

# --- Main Run ---
if __name__ == '__main__':
    with app.app_context():
        db.create_all() # Create database tables if they don't exist
    app.run(debug=True) # Set debug=False for production