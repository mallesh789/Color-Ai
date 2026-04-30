import os
from datetime import datetime, timezone, timedelta
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from colorizer import Colorizer

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff"}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "colorize_secret_key_2026")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "database.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

db = SQLAlchemy(app)
colorizer = Colorizer()

# ── Jinja2 custom filter: UTC → IST (UTC+5:30) formatter ────────────────────
IST = timedelta(hours=5, minutes=30)

@app.template_filter('fmt_dt')
def fmt_dt(value):
    """Convert a UTC datetime to IST and return a human-readable string."""
    if not value:
        return '—'
    # Attach UTC tzinfo if naive
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    ist_time = value.astimezone(timezone(IST))
    return ist_time.strftime('%d %b %Y, %I:%M %p')
# ─────────────────────────────────────────────────────────────────────────────

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    results = db.relationship("ColorizationResult", back_populates="user", lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class ColorizationResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    input_filename = db.Column(db.String(256), nullable=False)
    output_filename = db.Column(db.String(256), nullable=False)
    model_used = db.Column(db.String(32), nullable=False, default="tensorflow")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user = db.relationship("User", back_populates="results")


class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), nullable=False)
    rating = db.Column(db.Integer, default=5)
    comment = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    user = db.relationship("User", backref="feedbacks", lazy=True)


class ContactMessage(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), nullable=False)
    subject = db.Column(db.String(200), nullable=True)
    message = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


with app.app_context():
    db.create_all()

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    return User.query.get(user_id)

@app.route("/")
def home():
    return render_template("index.html", user=current_user())

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user():
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not email or not password:
            flash("Please complete all fields.", "warning")
            return render_template("signup.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("signup.html")

        if User.query.filter((User.username == username) | (User.email == email)).first():
            flash("Username or email already exists.", "danger")
            return render_template("signup.html")

        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        flash("Your account has been created. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("signup.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user():
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        identifier = request.form.get("identifier", "").strip()
        password = request.form.get("password", "")
        user = User.query.filter((User.username == identifier) | (User.email == identifier.lower())).first()

        if user and user.check_password(password):
            session["user_id"] = user.id
            flash(f"Welcome back, {user.username}!", "success")
            if user.is_admin:
                return redirect(url_for("admin_dashboard"))
            return redirect(url_for("dashboard"))
        flash("Invalid credentials. Please try again.", "danger")

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user_id", None)
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))

@app.route("/admin/dashboard")
def admin_dashboard():
    user = current_user()
    if not user or not user.is_admin:
        flash("Unauthorized access.", "danger")
        return redirect(url_for("home"))
    
    stats = {
        "users": User.query.count(),
        "predictions": ColorizationResult.query.count(),
        "feedbacks": Feedback.query.count(),
        "messages": ContactMessage.query.count(),
    }
    
    recent_feedbacks = Feedback.query.order_by(Feedback.created_at.desc()).limit(5).all()
    recent_messages = ContactMessage.query.order_by(ContactMessage.created_at.desc()).limit(5).all()
    
    return render_template("admin_dashboard.html", user=user, stats=stats, recent_feedbacks=recent_feedbacks, recent_messages=recent_messages)


@app.route("/dashboard")
def dashboard():
    user = current_user()
    if not user:
        return redirect(url_for("login"))
    recent = ColorizationResult.query.filter_by(user_id=user.id).order_by(ColorizationResult.created_at.desc()).limit(5).all()
    total_colorizations = ColorizationResult.query.filter_by(user_id=user.id).count()
    return render_template("dashboard.html", user=user, recent=recent, total_colorizations=total_colorizations)


@app.route("/admin/feedbacks")
def admin_feedbacks():
    user = current_user()
    if not user or not user.is_admin:
        flash("Unauthorized access.", "danger")
        return redirect(url_for("home"))
    feedbacks = Feedback.query.order_by(Feedback.created_at.desc()).all()
    return render_template("admin_feedbacks.html", user=user, feedbacks=feedbacks)


@app.route("/admin/messages")
def admin_messages():
    user = current_user()
    if not user or not user.is_admin:
        flash("Unauthorized access.", "danger")
        return redirect(url_for("home"))
    messages = ContactMessage.query.order_by(ContactMessage.created_at.desc()).all()
    return render_template("admin_messages.html", user=user, messages=messages)

@app.route("/history")
def history():
    user = current_user()
    if not user:
        return redirect(url_for("login"))
    results = ColorizationResult.query.filter_by(user_id=user.id).order_by(ColorizationResult.created_at.desc()).all()
    return render_template("history.html", user=user, results=results)

@app.route("/profile")
def profile():
    user = current_user()
    if not user:
        return redirect(url_for("login"))
    return render_template("profile.html", user=user)

@app.route("/about")
def about():
    return render_template("about.html", user=current_user())

@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        subject = request.form.get("subject", "General Inquiry")
        message = request.form.get("message")
        
        if not name or not email or not message:
            flash("Please fill in all required fields.", "warning")
            return redirect(url_for("contact"))
            
        new_message = ContactMessage(name=name, email=email, subject=subject, message=message)
        db.session.add(new_message)
        db.session.commit()
        
        flash("Thank you for your message! Our team will get back to you soon.", "success")
        return redirect(url_for("contact"))
    return render_template("contact.html", user=current_user())


@app.route("/submit-feedback", methods=["POST"])
def submit_feedback():
    name = request.form.get("name")
    email = request.form.get("email")
    rating = int(request.form.get("rating", 5))
    comment = request.form.get("comment")
    user_id = session.get("user_id")

    if not name or not comment:
        flash("Name and comment are required for feedback.", "warning")
        return redirect(url_for("home"))

    feedback = Feedback(name=name, email=email, rating=rating, comment=comment, user_id=user_id)
    db.session.add(feedback)
    db.session.commit()

    flash("Thank you for your valuable feedback!", "success")
    return redirect(url_for("home"))

@app.route("/upload", methods=["GET", "POST"])
def upload():
    user = current_user()
    if not user:
        return redirect(url_for("login"))

    if request.method == "POST":
        file = request.files.get("image_file")
        if not file or file.filename == "":
            flash("Please upload a grayscale image file.", "warning")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Unsupported file type. Use PNG, JPG, JPEG, BMP, or TIFF.", "danger")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        ts = datetime.utcnow().timestamp()
        input_path = os.path.join(app.config["UPLOAD_FOLDER"], f"input_{ts}_{filename}")
        output_path = os.path.join(app.config["UPLOAD_FOLDER"], f"colorized_{ts}_{filename}")
        file.save(input_path)

        # Perform colorization
        model_option = request.form.get("model_option", "auto")
        render_mode = request.form.get("render_mode", "pro")
        strength_option = float(request.form.get("strength_option", 1.0))

        try:
            colorizer.colorize_file(input_path, output_path, model_option=model_option, strength=strength_option, render_mode=render_mode)
        except Exception as exc:
            flash(f"Colorization failed: {exc}", "danger")
            return redirect(request.url)

        result = ColorizationResult(
            user_id=user.id,
            input_filename=os.path.basename(input_path),
            output_filename=os.path.basename(output_path),
            model_used=model_option,
        )
        db.session.add(result)
        db.session.commit()

        return redirect(url_for("result", result_id=result.id))

    return render_template("upload.html", user=user)

@app.route("/result/<int:result_id>")
def result(result_id):
    user = current_user()
    if not user:
        return redirect(url_for("login"))
    record = ColorizationResult.query.filter_by(id=result_id, user_id=user.id).first()
    if not record:
        flash("Result not found.", "warning")
        return redirect(url_for("dashboard"))
    return render_template(
        "result.html",
        user=user,
        input_image=record.input_filename,
        output_image=record.output_filename,
        model_used=record.model_used,
        created_at=record.created_at,
    )

@app.route("/uploads/<path:filename>")
def uploads(filename):
    return send_file(os.path.join(app.config["UPLOAD_FOLDER"], filename))

if __name__ == "__main__":
    app.run(debug=True, port=5000)
