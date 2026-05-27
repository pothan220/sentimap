import os
import logging
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
import gridfs
from datetime import datetime
from bson import ObjectId

logger = logging.getLogger(__name__)

MONGO_URI = os.environ["MONGO_URI"]  # Required — no silent fallback

client = MongoClient(MONGO_URI, server_api=ServerApi("1"))
db = client["pothan220"]
fs = gridfs.GridFS(db)

collection = db["submissions"]
users_collection = db["users"]


def save_file(data: bytes, filename: str, metadata: dict = None):
    return fs.put(data, filename=filename, metadata=metadata or {})


def get_file(file_id: str):
    try:
        oid = ObjectId(file_id)
        return fs.get(oid).read()
    except (gridfs.errors.NoFile, TypeError, ValueError):
        return None


def save_submission(user_email: str, doc_name: str, graph_file_id: str, legend_file_id: str):
    collection.insert_one({
        "user_email": user_email,
        "doc_name": doc_name,
        "graph_file_id": graph_file_id,
        "legend_file_id": legend_file_id,
        "timestamp": datetime.utcnow(),
    })


def get_user_submissions(user_email: str, limit: int = 10):
    return list(
        collection
        .find({"user_email": user_email})
        .sort("timestamp", -1)
        .limit(limit)
    )


def delete_submission(submission_id: str, user_email: str):
    """
    Delete a submission only if it belongs to the requesting user.
    Raises ValueError if not found or not owned by user_email.
    """
    submission = collection.find_one({
        "_id": ObjectId(submission_id),
        "user_email": user_email,   # ownership check
    })
    if not submission:
        raise ValueError("Submission not found or access denied")

    for key in ("graph_file_id", "legend_file_id"):
        if key in submission:
            try:
                fs.delete(ObjectId(submission[key]))
            except Exception as exc:
                logger.warning("Failed to delete file %s: %s", submission[key], exc)

    result = collection.delete_one({"_id": ObjectId(submission_id)})
    if result.deleted_count != 1:
        raise Exception("Failed to delete submission document")
