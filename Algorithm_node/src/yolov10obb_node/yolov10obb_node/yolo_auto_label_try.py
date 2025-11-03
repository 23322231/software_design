#!/usr/bin/env python3
from ultralytics import YOLO
import cv2
if __name__ == "__main__":
    # # Load a model
    s = "C:/Users/Tien/Desktop/My_GRCNN/runs/obb/train11/best.pt"  # path to a model file
    print(s)
    model = YOLO(s,task="obb")  # load an official model
    # Predict with the model


    results = model("C:/Users/Tien/Desktop/My_GRCNN/rgb_083_crop_1.png", conf=0.2, task="detect", single_cls=True)  # predict on an image
    masks = None
    # Access the results
    for result in results:
        #xy = result.masks.xy  # mask in polygon format
        #xyn = result.masks.xyn  # normalized
        #masks = result.masks.data  # mask in matrix format (num_objects x H x W)
        result.show()  # plot the masks on the image


