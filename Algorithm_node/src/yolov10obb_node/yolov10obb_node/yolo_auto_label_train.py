#!/usr/bin/env python3
from ultralytics import YOLO
from torch.utils import tensorboard
import cv2
#6
if __name__ == "__main__":
    # 選擇訓練模式
    # 直接用已訓練完的權重檔作為新訓練起點
    MODEL_PATH = "C:/Users/Tien/Desktop/My_GRCNN/yolov10n-obb.pt"
    print(f"用已訓練完的權重檔開始新訓練: {MODEL_PATH}")
    model = YOLO(MODEL_PATH, task="obb")
    #model.reset_weights()  # 這行會將所有權重隨機初始化
    # 開始訓練
    results = model.train(
        data="D:/Fusion_Cornell_Jacquard_4YOLOobb/Fusion_Cornell_Jacquard_4YOLOobb.yaml",  # YAML 配置檔路徑
        epochs=20,
        imgsz=1024,                 # 圖片尺寸（可調整）
        batch=8,               # 批次大小（可調整）
        amp=True,
        seed=42,
        single_cls=True,  # 單類別訓練
        rect=True,  # 矩形訓練
        optimizer='SGD',
        lr0=1.0e-3,  # 初始學習率
        lrf=0.00000001,
        cos_lr=False,  # 使用餘弦學習率調度
        degrees=90,  # 旋轉角度範圍
        conf=0.01,  # 與 args.yaml 一致
        iou=0.01,    # 與 args.yaml 一致
        max_det=500,  # 與 args.yaml 一致
        patience=100,  # 早停耐心值
        resume=False,  # 強制不使用 resume，直接新訓練
        exist_ok=False  # 允許覆蓋已存在的實驗資料夾
    )


