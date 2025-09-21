from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
import joblib
import datetime
import os
from bson.objectid import ObjectId
from typing import Optional

app = Flask(__name__)
CORS(app)

# Configuration
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
DB_NAME = "municipal_complaints"
COLLECTION_NAME = "complaints"
MODEL_VERSION = "1.3.0"  # bumped version since voting is added

# Connect to MongoDB
try:
    client = MongoClient(MONGODB_URI)
    db = client[DB_NAME]
    complaints_collection = db[COLLECTION_NAME]
    print("✅ MongoDB connected successfully!")
except Exception as e:
    print(f"❌ MongoDB connection error: {e}")
    db = None

# Define paths for ML components
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "random_forest_model_retrained.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "tfidf_vectorizer_retrained.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder_retrained.pkl")

# Load ML components
try:
    model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
    tfidf_vectorizer = joblib.load(VECTORIZER_PATH) if os.path.exists(VECTORIZER_PATH) else None
    label_encoder = joblib.load(ENCODER_PATH) if os.path.exists(ENCODER_PATH) else None

    if all([model, tfidf_vectorizer, label_encoder]):
        print(f"✅ All ML components loaded successfully! (v{MODEL_VERSION})")
    else:
        print("⚠️ Warning: Some ML components are missing!")
except Exception as e:
    print(f"❌ Error loading ML components: {e}")
    model, tfidf_vectorizer, label_encoder = None, None, None

# Define categories & keywords
CATEGORIES = [
    "Water Issues",
    "Road Issues",
    "Garbage Issues",
    "Electricity",
    "Drainage Issues",
    "Other"
]

CATEGORY_KEYWORDS = {
    "Water Issues": ["water", "drinking", "supply", "leak", "pipe", "tap", "smell", "taste", "pressure"],
    "Road Issues": ["road", "pothole", "asphalt", "street", "highway", "repair", "damage", "construction"],
    "Garbage Issues": ["garbage", "trash", "waste", "collection", "dump", "bin", "clean", "disposal"],
    "Electricity": ["electricity", "power", "outage", "blackout", "wire", "transformer", "voltage", "flickering"],
    "Drainage Issues": ["drainage", "sewer", "flood", "waterlogging", "blockage", "clog", "overflow"],
    "Other": ["noise", "loudspeaker", "park", "tree", "animal", "stray", "public", "nuisance"]
}

def manual_category_detection(complaint_text: str) -> Optional[str]:
    complaint_text = complaint_text.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword.lower() in complaint_text for keyword in keywords):
            print(f"🔧 Manual keyword match: {category}")
            return category
    return None

def validate_prediction(predicted_category: str, complaint_text: str) -> str:
    if predicted_category not in CATEGORIES:
        return "Other"
    return predicted_category

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "active",
        "model_version": MODEL_VERSION,
        "endpoints": ["/submit_complaint", "/get_categories", "/get_complaints", "/vote"],
        "categories": CATEGORIES
    })

@app.route("/submit_complaint", methods=["POST"])
def submit_complaint():
    try:
        data = request.json
        complaint_text = data.get("complaint", "").strip().lower()

        if len(complaint_text) < 10:
            return jsonify({"error": "Complaint must be at least 10 characters"}), 400

        # Categorization
        manual_category = manual_category_detection(complaint_text)
        
        if manual_category:
            predicted_category = manual_category
        elif model and tfidf_vectorizer and label_encoder:
            complaint_tfidf = tfidf_vectorizer.transform([complaint_text])
            predicted_category_num = model.predict(complaint_tfidf)[0]
            predicted_category = label_encoder.inverse_transform([predicted_category_num])[0]
            predicted_category = validate_prediction(predicted_category, complaint_text)
        else:
            predicted_category = manual_category_detection(complaint_text) or "Other"

        if predicted_category not in CATEGORIES:
            predicted_category = "Other"

        # Store complaint
        complaint_entry = {
            "complaint": complaint_text,
            "category": predicted_category,
            "timestamp": datetime.datetime.utcnow(),
            "prediction_source": "manual" if manual_category else "model",
            "model_version": MODEL_VERSION,
            "votes": 0  # initialize votes
        }
        result = complaints_collection.insert_one(complaint_entry)

        return jsonify({
            "message": "Complaint submitted successfully!",
            "category": predicted_category,
            "auto_corrected": bool(manual_category),
            "complaint_id": str(result.inserted_id)
        })

    except Exception as e:
        print(f"❌ Error in submit_complaint: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/get_categories", methods=["GET"])
def get_categories():
    try:
        return jsonify(CATEGORIES)
    except Exception as e:
        print(f"❌ Error in get_categories: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/get_complaints', methods=['GET'])
def get_complaints():
    try:
        category = request.args.get('category', 'All').strip()
        page = int(request.args.get('page', 1))
        per_page = 20
        
        query = {} if category == "All" else {
            "category": {"$regex": f"^{category}$", "$options": "i"}
        }
        
        complaints = list(complaints_collection.find(query)
            .sort("timestamp", -1)
            .skip((page - 1) * per_page)
            .limit(per_page))
        
        total = complaints_collection.count_documents(query)
        
        return jsonify({
            "complaints": [{
                "id": str(c["_id"]),
                "complaint": c["complaint"],
                "category": c["category"],
                "timestamp": c["timestamp"].strftime('%Y-%m-%d %H:%M:%S'),
                "prediction_source": c.get("prediction_source", "unknown"),
                "votes": c.get("votes", 0)
            } for c in complaints],
            "total": total,
            "page": page,
            "per_page": per_page
        })
    except Exception as e:
        print(f"❌ Error in get_complaints: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/vote", methods=["POST"])
def vote():
    try:
        data = request.json
        complaint_id = data.get("complaint_id")
        vote_type = data.get("vote", "up")  # "up" or "down"

        if not complaint_id:
            return jsonify({"error": "Complaint ID is required"}), 400

        complaint = complaints_collection.find_one({"_id": ObjectId(complaint_id)})
        if not complaint:
            return jsonify({"error": "Complaint not found"}), 404

        # Increment or decrement votes
        if vote_type == "up":
            complaints_collection.update_one(
                {"_id": ObjectId(complaint_id)},
                {"$inc": {"votes": 1}}
            )
        elif vote_type == "down":
            complaints_collection.update_one(
                {"_id": ObjectId(complaint_id)},
                {"$inc": {"votes": -1}}
            )
        else:
            return jsonify({"error": "Invalid vote type"}), 400

        updated = complaints_collection.find_one({"_id": ObjectId(complaint_id)})
        return jsonify({
            "message": "Vote updated successfully",
            "complaint_id": complaint_id,
            "votes": updated.get("votes", 0)
        })
    except Exception as e:
        print(f"❌ Error in vote: {e}")
        return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
