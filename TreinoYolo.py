from ultralytics import YOLO

# para marcar as imagens
# https://www.makesense.ai/

def main():
    # Load a model
    #model = YOLO("yolov8n.yaml")  # build a new model from scratch
    model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)

    # Use the model
    model.train(
    data="D:/14- Faculdade/Python/Aps_6_prd/escavadeira.yaml",
    epochs=50,
    device=0,
    imgsz=640,
    batch=2,
    workers=0,
    cache=False,
    augment=False  # desativa augmentations como mosaic
)
 # train the model
    metrics = model.val()  # evaluate model performance on the validation set
    # results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image
    # path = model.export(format="onnx")  # export the model to ONNX format
    # print("path", path)


if __name__ == '__main__':
    # freeze_support()
    main()