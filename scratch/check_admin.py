
import os
from flask import Flask
from flask_sqlalchemy import SQLAlchemy

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "database.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

with app.app_context():
    admins = User.query.filter_by(is_admin=True).all()
    print(f"Found {len(admins)} admins.")
    for admin in admins:
        print(f"Admin: {admin.username} ({admin.email})")

    if not admins:
        print("No admin found. Creating a default admin: admin / admin123")
        from werkzeug.security import generate_password_hash
        new_admin = User(
            username="admin",
            email="admin@example.com",
            password_hash=generate_password_hash("admin123"),
            is_admin=True
        )
        db.session.add(new_admin)
        db.session.commit()
        print("Admin created.")
