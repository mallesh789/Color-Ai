
import os
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "database.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), nullable=False)
    rating = db.Column(db.Integer, default=5)
    comment = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class ContactMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), nullable=False)
    subject = db.Column(db.String(200), nullable=True)
    message = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    # Add dummy feedback
    if Feedback.query.count() == 0:
        f1 = Feedback(name="John Doe", email="john@example.com", rating=5, comment="Amazing colorization! It really brought my old photos to life.")
        f2 = Feedback(name="Jane Smith", email="jane@example.com", rating=4, comment="Great results, but would love to see more model options.")
        db.session.add_all([f1, f2])
        print("Added dummy feedback.")
    
    # Add dummy messages
    if ContactMessage.query.count() == 0:
        m1 = ContactMessage(name="Business Inquiry", email="biz@startup.com", subject="Partnership Opportunity", message="We are interested in integrating your AI API into our platform.")
        m2 = ContactMessage(name="Support", email="user@help.com", subject="Image format question", message="Does the tool support TIFF files with alpha channels?")
        db.session.add_all([m1, m2])
        print("Added dummy messages.")
    
    db.session.commit()
