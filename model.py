from ultralytics import YOLO

model = YOLO("models/yolov8n.pt" )
# make the runtime onnx
model.export(format="onnx")
# run inference
