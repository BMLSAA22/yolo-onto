"""Flask API for Object Detection using YOLOv8 model"""

import numpy as np
import cv2
from flask import Flask, request, jsonify
import os
from dotenv import load_dotenv
from model import model
from fuseki import FusekiClient

load_dotenv()

FUSEKI_URL = os.getenv("FUSEKI_URL")
FUSEKI_DATASET = os.getenv("FUSEKI_DATASET")
FUSEKI_USER = os.getenv("FUSEKI_USER")
FUSEKI_PASSWORD = os.getenv("FUSEKI_PASSWORD")

# run inference using flask api


fuseki = FusekiClient(
    endpoint_url=FUSEKI_URL,
    dataset_name=FUSEKI_DATASET,
    username=FUSEKI_USER,
    password=FUSEKI_PASSWORD,
)
app = Flask(__name__)

def decode_image(file_bytes):
    npimg = np.frombuffer(file_bytes, np.uint8)
    return cv2.imdecode(npimg, cv2.IMREAD_COLOR)

@app.route("/detect", methods=["POST"])
def predict():
    """Endpoint to handle image upload and return detections."""
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400
    iou = request.form.get("iou", default=0.5, type=float)
    conf = request.form.get("conf", default=0.5, type=float)
    img = request.files["image"].read()
    img = decode_image(img)
    height, width = img.shape[:2]
    results = model.predict(source=img, iou=iou, conf=conf , save=True)
    boxes = results[0].boxes
    detections = []
    # Parse detections
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
        cls_name = model.names[cls_id] if hasattr(model, "names") else str(cls_id)

        detections.append(
            {
                "class_name": cls_name,
                "class_id": cls_id,
                "confidence": round(conf, 2),
                "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
        )
    # Convert detections to RDF and upload to Fuseki
    rdf_data = FusekiClient.detections_to_rdf(detections)
    fuseki.upload_data(rdf_data, data_format="text/turtle")
    response = {
        "success": True,
        "count": len(detections),
        "detections": detections,
        "image_size": {"width": width, "height": height},
    }

    return jsonify(response)


# serve the api
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
