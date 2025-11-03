#!/usr/bin/env python3
from ultralytics import YOLO
import cv2
import os
import numpy as np
import math
import shutil
import matplotlib.pyplot as plt

DATAPATH = "C:/Users/Tien/Desktop/captured_images_block"

# 全局裁切參數
CROP_PARAMS = {
    'center_crop': True,
    'width': 500,
    'height': 350,
    'offset_x': 0,
    'offset_y': 0
}

def crop_image(image, crop_params):
    """
    裁切圖片
    crop_params: dict with keys 'x', 'y', 'width', 'height'
    或者是 tuple (x, y, width, height)
    或者包含 'center_crop' 參數的字典
    """
    if isinstance(crop_params, dict) and 'center_crop' in crop_params:
        # 中心裁切模式
        h, w = image.shape[:2]
        crop_w = crop_params['width']
        crop_h = crop_params['height']
        offset_x = crop_params.get('offset_x', 0)
        offset_y = crop_params.get('offset_y', 0)

        # 計算中心位置
        center_x = w // 2
        center_y = h // 2

        # 計算裁切起始點（加上 offset）
        x = center_x - crop_w // 2 + offset_x
        y = center_y - crop_h // 2 + offset_y

        # 確保裁切範圍不超出圖片邊界
        x = max(0, min(x, w - crop_w))
        y = max(0, min(y, h - crop_h))

        print(f"原圖尺寸: {w}x{h}, 中心: ({center_x}, {center_y})")
        print(f"裁切區域: ({x}, {y}) -> ({x+crop_w}, {y+crop_h}), offset: ({offset_x}, {offset_y})")

        return image[y:y+crop_h, x:x+crop_w]

    elif isinstance(crop_params, dict):
        x, y, w, h = crop_params['x'], crop_params['y'], crop_params['width'], crop_params['height']
    else:
        x, y, w, h = crop_params

    return image[y:y+h, x:x+w]

def show_difference_npz_png():
    rgbs_dir = os.listdir(os.path.join(DATAPATH, "rgb"))
    depths_dir = os.listdir(os.path.join(DATAPATH, "depth"))

    rgb_file = os.path.join(DATAPATH, "rgb", "rgb_001.png")
    depth_file_npz = os.path.join(DATAPATH, "depth", "depth_001.npz")
    depth_file_png = os.path.join(DATAPATH, "depth", "depth_001.png")

    # 讀取 RGB 圖片
    rgb_image = cv2.imread(rgb_file)
    rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)  # 轉換為 RGB 格式

    # 讀取深度圖片 (npz 格式)
    depth_data = np.load(depth_file_npz)
    depth_image = depth_data['depth']  # 假設深度資料存在 'depth' 鍵中

    # 或者讀取深度圖片 (png 格式)
    depth_image_png = cv2.imread(depth_file_png, cv2.IMREAD_UNCHANGED)

    # 設定裁切參數 (中心裁切 320x320)
    crop_params = {
        'center_crop': True,
        'width': 400,
        'height': 300,
        'offset_x': 0,
        'offset_y': 0
    }

    # 對三張圖片進行裁切
    print("裁切 RGB 圖片...")
    rgb_image_cropped = crop_image(rgb_image, crop_params)

    print("裁切深度圖片 (NPZ)...")
    depth_image_cropped = crop_image(depth_image, crop_params)

    print("裁切深度圖片 (PNG)...")
    depth_image_png_cropped = crop_image(depth_image_png, crop_params)

    # 使用 matplotlib 顯示原圖和裁切後的圖片
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 第一行：顯示原圖
    axes[0, 0].imshow(rgb_image)
    axes[0, 0].set_title('Original RGB Image')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(depth_image, cmap='jet')
    axes[0, 1].set_title('Original Depth Image (NPZ)')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(depth_image_png, cmap='gray')
    axes[0, 2].set_title('Original Depth Image (PNG)')
    axes[0, 2].axis('off')

    # 第二行：顯示裁切後的圖片
    axes[1, 0].imshow(rgb_image_cropped)
    axes[1, 0].set_title('Cropped RGB Image')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(depth_image_cropped, cmap='gray')
    axes[1, 1].set_title('Cropped Depth Image (NPZ)')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(depth_image_png_cropped, cmap='gray')
    axes[1, 2].set_title('Cropped Depth Image (PNG)')
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.show()

    # 列印圖片資訊
    print("\n=== 原圖資訊 ===")
    print(f"RGB image shape: {rgb_image.shape}")
    print(f"Depth image (NPZ) shape: {depth_image.shape}")
    print(f"Depth image (PNG) shape: {depth_image_png.shape}")
    print(f"Depth image (NPZ) data type: {depth_image.dtype}")
    print(f"Depth image (PNG) data type: {depth_image_png.dtype}")

    print("\n=== 裁切後圖片資訊 ===")
    print(f"Cropped RGB image shape: {rgb_image_cropped.shape}")
    print(f"Cropped Depth image (NPZ) shape: {depth_image_cropped.shape}")
    print(f"Cropped Depth image (PNG) shape: {depth_image_png_cropped.shape}")
    print(f"Cropped Depth image (NPZ) data type: {depth_image_cropped.dtype}")
    print(f"Cropped Depth image (PNG) data type: {depth_image_png_cropped.dtype}")

def yolo_inference_on_cropped_images(rgb_image, model_path="runs/obb/train2/weights/best.pt", conf_threshold=0.1, show_results=True):
    """
    對裁切後的圖片進行 YOLO 推理

    Args:
        rgb_image: 原始 RGB 圖片
        model_path: YOLO 模型路徑
        conf_threshold: 信心度閾值
        show_results: 是否顯示結果

    Returns:
        dict: 包含偵測結果的字典
    """
    global CROP_PARAMS

    # 載入 YOLO 模型
    print(f"載入 YOLO 模型: {model_path}")
    model = YOLO(model_path, task="obb")

    # 對 RGB 圖片進行裁切
    rgb_image_cropped = crop_image(rgb_image, CROP_PARAMS)

    results = model.predict(source=rgb_image_cropped, conf=conf_threshold, verbose=False)

    # 處理推理結果
    detection_results = {
        'success': False,
        'num_detections': 0,
        'boxes': [],
        'confidences': [],
        'class_ids': [],
        'annotated_image': None
    }

    if len(results) > 0 and hasattr(results[0], 'obb') and results[0].obb is not None:
        result = results[0]
        boxes = result.obb.xyxyxyxy.cpu().numpy()
        confidences = result.obb.conf.cpu().numpy()
        class_ids = result.obb.cls.cpu().numpy()

        detection_results['success'] = True
        detection_results['num_detections'] = len(boxes)
        detection_results['boxes'] = boxes
        detection_results['confidences'] = confidences
        detection_results['class_ids'] = class_ids

        print(f"偵測到 {len(boxes)} 個物件:")
        for idx, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
            print(f"  物件 {idx+1}: 類別ID={int(cls_id)}, 信心度={conf:.4f}")

        # 在原圖上畫出偵測結果
        annotated_image = draw_predictions_on_cropped_image(rgb_image, result, CROP_PARAMS)
        detection_results['annotated_image'] = annotated_image

        if show_results:
            # 使用 matplotlib 顯示結果
            plt.figure(figsize=(12, 8))
            plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
            plt.title('YOLO Detection Results')
            plt.axis('off')
            plt.show()

    else:
        print("未偵測到任何物件")
        detection_results['annotated_image'] = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

        if show_results:
            # 顯示原圖和裁切結果
            plt.figure(figsize=(12, 8))
            plt.imshow(rgb_image_cropped)
            plt.title('No Detection Results')
            plt.axis('off')
            plt.show()

    return detection_results

def draw_predictions_on_cropped_image(original_image, result, crop_params):
    """
    在原圖上畫出裁切區域和偵測結果
    """
    annotated_image = original_image.copy()

    # 計算裁切區域的偏移
    h, w = original_image.shape[:2]
    crop_w = crop_params['width']
    crop_h = crop_params['height']
    offset_x_param = crop_params.get('offset_x', 0)
    offset_y_param = crop_params.get('offset_y', 0)

    center_x = w // 2
    center_y = h // 2
    offset_x = center_x - crop_w // 2 + offset_x_param
    offset_y = center_y - crop_h // 2 + offset_y_param

    # 確保偏移不超出邊界
    offset_x = max(0, min(offset_x, w - crop_w))
    offset_y = max(0, min(offset_y, h - crop_h))

    # 畫出裁切區域
    cv2.rectangle(annotated_image,
                 (offset_x, offset_y),
                 (offset_x + crop_w, offset_y + crop_h),
                 (255, 0, 0), 2)
    cv2.putText(annotated_image, "Crop Area",
               (offset_x, offset_y-10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # 畫出偵測結果
    if hasattr(result, 'obb') and result.obb is not None:
        boxes = result.obb.xyxyxyxy.cpu().numpy()
        confidences = result.obb.conf.cpu().numpy()
        class_ids = result.obb.cls.cpu().numpy()

        for box, conf, cls_id in zip(boxes, confidences, class_ids):
            # 調整座標偏移到原圖座標系
            adjusted_box = box.copy()
            adjusted_box[:, 0] += offset_x
            adjusted_box[:, 1] += offset_y

            # 畫旋轉框
            pts = adjusted_box.astype(np.int32)
            cv2.polylines(annotated_image, [pts], True, (0, 255, 0), 2)

            # 畫信心度和類別
            center = np.mean(pts, axis=0).astype(int)
            text = f"Class:{int(cls_id)}, Conf:{conf:.2f}"
            cv2.putText(annotated_image, text, (center[0]-50, center[1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return annotated_image

def yolo_obb_to_cornell_format(box, confidence, class_id, original_image_size):
    """
    將 YOLO OBB (Oriented Bounding Box) 轉換為 Cornell 格式

    Args:
        box: YOLO OBB 的8個點座標 (4x2 numpy array)
        confidence: 信心度
        class_id: 類別ID
        original_image_size: 原圖尺寸 (height, width)

    Returns:
        cornell_lines: Cornell 格式的行列表
    """
    global CROP_PARAMS

    # 調整座標到原圖座標系
    adjusted_box = box.copy()

    if CROP_PARAMS and 'center_crop' in CROP_PARAMS:
        h, w = original_image_size
        crop_w = CROP_PARAMS['width']
        crop_h = CROP_PARAMS['height']
        offset_x_param = CROP_PARAMS.get('offset_x', 0)
        offset_y_param = CROP_PARAMS.get('offset_y', 0)

        # 計算裁切區域的偏移
        center_x = w // 2
        center_y = h // 2
        offset_x = center_x - crop_w // 2 + offset_x_param
        offset_y = center_y - crop_h // 2 + offset_y_param

        # 確保偏移不超出邊界
        offset_x = max(0, min(offset_x, w - crop_w))
        offset_y = max(0, min(offset_y, h - crop_h))

        # 調整座標
        adjusted_box[:, 0] += offset_x  # x 座標
        adjusted_box[:, 1] += offset_y  # y 座標

    # Cornell 格式需要四個點的座標，格式為 "x y"
    cornell_lines = []
    for i in range(4):
        x = adjusted_box[i, 0]
        y = adjusted_box[i, 1]
        cornell_lines.append(f"{x:.0f} {y:.0f}")

    return cornell_lines

def to_cornell_dataset(detection_results, rgb_image, output_dir, base_filename, depth_file_npz=None):
    """
    將 YOLO 偵測結果轉換為 Cornell Dataset 格式

    Args:
        detection_results: YOLO 偵測結果字典
        rgb_image: RGB 圖片
        output_dir: 輸出目錄
        base_filename: 基本檔名（不含副檔名）
        depth_file_npz: 深度檔案路徑（NPZ 格式，可選）
    """
    if not detection_results['success']:
        print(f"警告: 沒有偵測結果，跳過 Cornell 格式轉換: {base_filename}")
        return

    # 創建輸出目錄
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"創建輸出目錄: {output_dir}")

    # 獲取偵測結果
    boxes = detection_results['boxes']
    confidences = detection_results['confidences']
    class_ids = detection_results['class_ids']

    # Cornell 格式檔案路徑
    cornell_filename = os.path.join(output_dir, f"{base_filename}cpos.txt")
    rgb_filename = os.path.join(output_dir, f"{base_filename}r.png")
    depth_filename = os.path.join(output_dir, f"{base_filename}d.tiff")

    # 收集所有檢測結果的 Cornell 格式座標
    all_cornell_lines = []

    for idx, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
        # 轉換為 Cornell 格式
        cornell_lines = yolo_obb_to_cornell_format(
            box, conf, cls_id, rgb_image.shape[:2]
        )

        # 將這個物件的四個點座標加入到總列表中
        all_cornell_lines.extend(cornell_lines)

        print(f"物件 {idx+1}: 信心度 {conf:.4f}, 類別ID {int(cls_id)}")

    # 將所有座標點寫入同一個檔案
    with open(cornell_filename, 'w') as f:
        for line in all_cornell_lines:
            f.write(line + '\n')

    # 保存 RGB 圖片 (原圖)
    rgb_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(rgb_filename, rgb_bgr)

    # 保存深度圖片 (原圖)
    if depth_file_npz and os.path.exists(depth_file_npz):
        # 從 NPZ 檔案讀取深度資料
        depth_data = np.load(depth_file_npz)
        depth_image = depth_data['depth']

        if depth_image.dtype != np.uint16:
            # 將深度圖轉換為 16-bit 格式
            depth_normalized = ((depth_image - depth_image.min()) / (depth_image.max() - depth_image.min()) * 65535).astype(np.uint16)
            cv2.imwrite(depth_filename, depth_normalized)
        else:
            cv2.imwrite(depth_filename, depth_image)
    else:
        print(f"警告: 沒有深度圖資料，跳過深度圖保存: {base_filename}")

    print(f"Cornell 格式檔案已保存:")
    print(f"  標註檔: {cornell_filename}")
    print(f"  RGB 圖片: {rgb_filename}")
    print(f"  深度圖: {depth_filename}")
    print(f"  包含 {len(boxes)} 個物件，共 {len(all_cornell_lines)} 個座標點")

def yolo_obb_to_yolo_format(box, confidence, class_id, image_size):
    """
    將 YOLO OBB 座標轉換為 YOLO 標準格式 (歸一化座標)

    Args:
        box: YOLO OBB 的8個點座標 (4x2 numpy array)
        confidence: 信心度
        class_id: 類別ID
        image_size: 圖片尺寸 (height, width)

    Returns:
        yolo_line: YOLO 格式的標註行
    """
    global CROP_PARAMS

    h, w = image_size
    adjusted_box = box.copy()

    # 如果有裁切，需要調整座標回到裁切後的圖片座標系
    if CROP_PARAMS and 'center_crop' in CROP_PARAMS:
        # 這裡的座標已經是在裁切後的圖片中的座標
        # 所以使用裁切後的尺寸進行歸一化
        h = CROP_PARAMS['height']
        w = CROP_PARAMS['width']

    # 將座標歸一化到 [0, 1] 範圍
    normalized_box = adjusted_box.copy()
    normalized_box[:, 0] /= w  # x 座標歸一化
    normalized_box[:, 1] /= h  # y 座標歸一化

    # YOLO OBB 格式: class_id x1 y1 x2 y2 x3 y3 x4 y4
    yolo_line = f"{int(class_id)}"
    for i in range(4):
        x = normalized_box[i, 0]
        y = normalized_box[i, 1]
        yolo_line += f" {x:.6f} {y:.6f}"

    return yolo_line

def to_yolo_obb_dataset(detection_results, rgb_image, output_dir, base_filename, depth_file_npz=None):
    """
    將 YOLO 偵測結果轉換為 YOLO OBB Dataset 格式

    Args:
        detection_results: YOLO 偵測結果字典
        rgb_image: RGB 圖片
        output_dir: 輸出目錄
        base_filename: 基本檔名（不含副檔名）
        depth_file_npz: 深度檔案路徑（NPZ 格式，可選）
    """
    if not detection_results['success']:
        print(f"警告: 沒有偵測結果，跳過 YOLO OBB 格式轉換: {base_filename}")
        return

    # 創建輸出目錄
    images_dir = os.path.join(output_dir, "images")
    labels_dir = os.path.join(output_dir, "labels")
    depth_dir = os.path.join(output_dir, "depth")

    for dir_path in [images_dir, labels_dir, depth_dir]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"創建輸出目錄: {dir_path}")

    # 獲取偵測結果
    boxes = detection_results['boxes']
    confidences = detection_results['confidences']
    class_ids = detection_results['class_ids']

    # 檔案路徑
    image_filename = os.path.join(images_dir, f"{base_filename}.jpg")
    label_filename = os.path.join(labels_dir, f"{base_filename}.txt")
    depth_filename = os.path.join(depth_dir, f"{base_filename}.npz")

    # 保存圖片 (使用原圖)
    rgb_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(image_filename, rgb_bgr)

    # 保存深度圖片 (NPZ 格式)
    if depth_file_npz and os.path.exists(depth_file_npz):
        # 直接複製 NPZ 檔案
        shutil.copy2(depth_file_npz, depth_filename)
        print(f"深度檔案已複製: {depth_filename}")
    else:
        print(f"警告: 沒有深度圖資料，跳過深度圖保存: {base_filename}")

    # 收集所有檢測結果的 YOLO 格式標註
    yolo_lines = []

    for idx, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
        # 轉換為 YOLO 格式 (基於原圖尺寸)
        yolo_line = yolo_obb_to_yolo_format(
            box, conf, cls_id, rgb_image.shape[:2]
        )
        yolo_lines.append(yolo_line)

        print(f"物件 {idx+1}: 類別ID {int(cls_id)}, 信心度 {conf:.4f}")

    # 將所有標註寫入檔案
    with open(label_filename, 'w') as f:
        for line in yolo_lines:
            f.write(line + '\n')

    print(f"YOLO OBB 格式檔案已保存:")
    print(f"  圖片檔: {image_filename}")
    print(f"  標註檔: {label_filename}")
    print(f"  包含 {len(boxes)} 個物件標註")

    # 創建 data.yaml 配置檔案
    yaml_filename = os.path.join(output_dir, "data.yaml")
    if not os.path.exists(yaml_filename):
        yaml_content = f"""# YOLO OBB Dataset Configuration
            path: {output_dir}
            train: images
            val: images

            # Classes
            nc: 1  # number of classes
            names: ['object']  # class names
            """
        with open(yaml_filename, 'w') as f:
            f.write(yaml_content)
        print(f"  配置檔: {yaml_filename}")

def batch_process_images(
    data_path,
    model_path="runs/obb/train2/weights/best.pt",
    conf_threshold=0.1,
    output_base_dir="C:/Users/Tien/Desktop/My_GRCNN",
    generate_cornell=True,
    generate_yolo_obb=True,
    show_results=False
):
    """
    批次處理資料夾中的所有圖片

    Args:
        data_path: 包含 rgb 和 depth 資料夾的根目錄
        model_path: YOLO 模型路徑
        conf_threshold: 信心度閾值
        output_base_dir: 輸出根目錄
        generate_cornell: 是否生成 Cornell 格式
        generate_yolo_obb: 是否生成 YOLO OBB 格式
        show_results: 是否顯示每張圖片的結果

    Returns:
        dict: 處理結果統計
    """
    import time
    from pathlib import Path

    print(f"開始批次處理: {data_path}")
    print(f"模型路徑: {model_path}")
    print(f"信心度閾值: {conf_threshold}")
    print(f"輸出目錄: {output_base_dir}")
    print(f"生成 Cornell 格式: {generate_cornell}")
    print(f"生成 YOLO OBB 格式: {generate_yolo_obb}")
    print("-" * 60)

    # 設定目錄路徑
    rgb_dir = os.path.join(data_path, "rgb")
    depth_dir = os.path.join(data_path, "depth")

    # 檢查目錄是否存在
    if not os.path.exists(rgb_dir):
        print(f"錯誤: RGB 目錄不存在: {rgb_dir}")
        return None

    if not os.path.exists(depth_dir):
        print(f"警告: 深度目錄不存在: {depth_dir}")

    # 獲取所有 RGB 圖片檔案
    rgb_files = []
    for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
        rgb_files.extend([f for f in os.listdir(rgb_dir) if f.lower().endswith(ext)])

    rgb_files.sort()
    total_files = len(rgb_files)

    if total_files == 0:
        print("錯誤: 沒有找到任何圖片檔案")
        return None

    print(f"找到 {total_files} 張圖片檔案")

    # 設定輸出目錄
    cornell_dir = os.path.join(output_base_dir, "cornell_dataset")
    yolo_obb_dir = os.path.join(output_base_dir, "yolo_obb_dataset")

    # 載入 YOLO 模型（只載入一次）
    print("載入 YOLO 模型...")
    try:
        model = YOLO(model_path, task="obb")
        print("模型載入成功")
    except Exception as e:
        print(f"錯誤: 模型載入失敗 - {e}")
        return None

    # 統計變數
    stats = {
        'total_processed': 0,
        'successful_detections': 0,
        'failed_detections': 0,
        'total_objects': 0,
        'cornell_saved': 0,
        'yolo_obb_saved': 0,
        'errors': []
    }

    start_time = time.time()

    # 逐一處理每張圖片
    for idx, rgb_filename in enumerate(rgb_files, 1):
        print(f"\n[{idx}/{total_files}] 處理: {rgb_filename}")

        try:
            # 讀取 RGB 圖片
            rgb_path = os.path.join(rgb_dir, rgb_filename)
            rgb_image = cv2.imread(rgb_path)

            if rgb_image is None:
                print(f"  錯誤: 無法讀取圖片 {rgb_filename}")
                stats['errors'].append(f"無法讀取圖片: {rgb_filename}")
                continue

            rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)

            # 尋找對應的深度檔案
            base_name = os.path.splitext(rgb_filename)[0]
            depth_file_npz = None

            # 嘗試不同的深度檔案命名模式
            possible_depth_names = [
                f"{base_name}.npz",
                f"depth_{base_name.replace('rgb_', '')}.npz",
                f"{base_name.replace('rgb_', 'depth_')}.npz"
            ]

            for depth_name in possible_depth_names:
                depth_path = os.path.join(depth_dir, depth_name)
                if os.path.exists(depth_path):
                    depth_file_npz = depth_path
                    break

            if depth_file_npz:
                print(f"  找到深度檔案: {os.path.basename(depth_file_npz)}")
            else:
                print(f"  警告: 未找到對應的深度檔案")

            # 執行 YOLO 推理
            rgb_image_cropped = crop_image(rgb_image, CROP_PARAMS)
            results = model.predict(source=rgb_image_cropped, conf=conf_threshold, verbose=False)

            # 處理推理結果
            detection_results = {
                'success': False,
                'num_detections': 0,
                'boxes': [],
                'confidences': [],
                'class_ids': [],
                'annotated_image': None
            }

            if len(results) > 0 and hasattr(results[0], 'obb') and results[0].obb is not None:
                result = results[0]
                boxes = result.obb.xyxyxyxy.cpu().numpy()
                confidences = result.obb.conf.cpu().numpy()
                class_ids = result.obb.cls.cpu().numpy()

                detection_results['success'] = True
                detection_results['num_detections'] = len(boxes)
                detection_results['boxes'] = boxes
                detection_results['confidences'] = confidences
                detection_results['class_ids'] = class_ids

                print(f"  偵測到 {len(boxes)} 個物件")

                # 在原圖上畫出偵測結果
                annotated_image = draw_predictions_on_cropped_image(rgb_image, result, CROP_PARAMS)
                detection_results['annotated_image'] = annotated_image

                stats['successful_detections'] += 1
                stats['total_objects'] += len(boxes)

                if show_results:
                    plt.figure(figsize=(12, 8))
                    plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
                    plt.title(f'Detection Results - {rgb_filename}')
                    plt.axis('off')
                    plt.show()
            else:
                print(f"  未偵測到任何物件")
                stats['failed_detections'] += 1
                detection_results['annotated_image'] = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

            # 生成檔案名稱
            file_number = base_name.replace('rgb_', '').replace('rgb', '').zfill(3)
            if not file_number:
                file_number = f"{idx:03d}"

            # 轉換為 Cornell 格式
            if generate_cornell and detection_results['success']:
                cornell_filename = f"pcd{file_number}"
                to_cornell_dataset(
                    detection_results=detection_results,
                    rgb_image=rgb_image,
                    output_dir=cornell_dir,
                    base_filename=cornell_filename,
                    depth_file_npz=depth_file_npz
                )
                stats['cornell_saved'] += 1

            # 轉換為 YOLO OBB 格式
            if generate_yolo_obb and detection_results['success']:
                yolo_filename = f"img{file_number}"
                to_yolo_obb_dataset(
                    detection_results=detection_results,
                    rgb_image=rgb_image,
                    output_dir=yolo_obb_dir,
                    base_filename=yolo_filename,
                    depth_file_npz=depth_file_npz
                )
                stats['yolo_obb_saved'] += 1

            stats['total_processed'] += 1

            # 顯示進度
            elapsed_time = time.time() - start_time
            avg_time = elapsed_time / stats['total_processed']
            remaining_time = avg_time * (total_files - stats['total_processed'])

            print(f"  進度: {idx}/{total_files} ({idx/total_files*100:.1f}%) - "
                  f"已用時間: {elapsed_time:.1f}s - "
                  f"預估剩餘: {remaining_time:.1f}s")

        except Exception as e:
            error_msg = f"處理 {rgb_filename} 時發生錯誤: {str(e)}"
            print(f"  錯誤: {error_msg}")
            stats['errors'].append(error_msg)
            continue

    # 顯示最終統計
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("批次處理完成！")
    print("=" * 60)
    print(f"總處理時間: {total_time:.2f} 秒")
    print(f"平均每張圖片: {total_time/stats['total_processed']:.2f} 秒")
    print(f"總檔案數: {total_files}")
    print(f"成功處理: {stats['total_processed']}")
    print(f"成功偵測: {stats['successful_detections']}")
    print(f"未偵測到物件: {stats['failed_detections']}")
    print(f"總偵測物件數: {stats['total_objects']}")

    if generate_cornell:
        print(f"Cornell 格式檔案: {stats['cornell_saved']}")
    if generate_yolo_obb:
        print(f"YOLO OBB 格式檔案: {stats['yolo_obb_saved']}")

    if stats['errors']:
        print(f"\n錯誤數量: {len(stats['errors'])}")
        for error in stats['errors'][:5]:  # 只顯示前5個錯誤
            print(f"  - {error}")
        if len(stats['errors']) > 5:
            print(f"  ... 還有 {len(stats['errors']) - 5} 個錯誤")

    return stats
if __name__ == "__main__":

    # 設定處理模式
    BATCH_MODE = True  # 設為 True 進行批次處理，False 進行單張處理

    if BATCH_MODE:
        # 批次處理模式
        print("=== 批次處理模式 ===")

        # 批次處理參數
        batch_params = {
            'data_path': DATAPATH,
            'model_path': "C:/Users/Tien/Desktop/My_GRCNN/runs/obb/train11/best.pt",
            'conf_threshold': 0.2,
            'output_base_dir': "C:/Users/Tien/Desktop/My_GRCNN",
            'generate_cornell': False,
            'generate_yolo_obb': False,
            'show_results': True  # 批次處理時通常不顯示每張圖片結果
        }

        # 執行批次處理
        stats = batch_process_images(**batch_params)

        if stats:
            print(f"\n批次處理統計結果:")
            print(f"  成功率: {stats['successful_detections']}/{stats['total_processed']} ({stats['successful_detections']/stats['total_processed']*100:.1f}%)")
            print(f"  平均每張圖片偵測物件數: {stats['total_objects']/max(stats['successful_detections'], 1):.1f}")

    else:
        # 單張處理模式
        print("=== 單張處理模式 ===")

        rgbs_dir = os.listdir(os.path.join(DATAPATH, "rgb"))
        depths_dir = os.listdir(os.path.join(DATAPATH, "depth"))

        rgb_file = os.path.join(DATAPATH, "rgb", "rgb_001.png")
        depth_file_npz = os.path.join(DATAPATH, "depth", "depth_001.npz")

        # 讀取 RGB 圖片
        rgb_image = cv2.imread(rgb_file)
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)  # 轉換為 RGB 格式

        # 執行 YOLO 推理
        detection_results = yolo_inference_on_cropped_images(
            rgb_image=rgb_image,
            model_path="runs/obb/train2/weights/best.pt",
            conf_threshold=0.1,
            show_results=True
        )

        # 顯示偵測結果摘要
        print(f"\n=== 偵測結果摘要 ===")
        print(f"偵測成功: {detection_results['success']}")
        print(f"偵測物件數量: {detection_results['num_detections']}")
        if detection_results['success']:
            print(f"信心度範圍: {detection_results['confidences'].min():.4f} - {detection_results['confidences'].max():.4f}")
            print(f"類別ID: {list(set(detection_results['class_ids'].astype(int)))}")

        # 轉換為 Cornell Dataset 格式
        cornell_dir = "C:/Users/Tien/Desktop/My_GRCNN/cornell_dataset"
        yolo_obb_dir = "C:/Users/Tien/Desktop/My_GRCNN/yolo_obb_dataset"

        if detection_results['success']:
            print(f"\n=== 轉換為 Cornell Dataset 格式 ===")
            to_cornell_dataset(
                detection_results=detection_results,
                rgb_image=rgb_image,
                output_dir=cornell_dir,
                base_filename="pcd0001",
                depth_file_npz=depth_file_npz
            )

            print(f"\n=== 轉換為 YOLO OBB Dataset 格式 ===")
            to_yolo_obb_dataset(
                detection_results=detection_results,
                rgb_image=rgb_image,
                output_dir=yolo_obb_dir,
                base_filename="img0001",
                depth_file_npz=depth_file_npz
            )
        else:
            print("沒有偵測結果，跳過格式轉換")




