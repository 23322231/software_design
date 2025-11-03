#!/usr/bin/env python3
"""
Yolo 推理節點
"""

import time
import random
from typing import Dict, Any
from math import pi
import rclpy
from ai_service_base import ROS2InferenceServiceNodeV2
from sensor_msgs.msg import Image
import cv2
from cv_bridge import CvBridge
from ultralytics import YOLO  # 假設使用 ultralytics 庫來載入 YOLO 模型
import numpy as np
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

class YoloV10OBBInferenceNode(ROS2InferenceServiceNodeV2):
    def __init__(self, node_name: str = 'yolov10obb_inference_node'):
        super().__init__(node_name)
        self._is_model_initialized = self.initialize_model()
        self.get_logger().info(f"Yolo 推理節點已啟動")
        self.cv_bridge = CvBridge()
        self.model = YOLO("/workspaces/AI_Robot_ws/Algorithm_ROS2_pkgs/src/yolov10obb_node/yolov10obb_node/yolov10obb_best.pt")  # 載入 YOLO 模型
        self.result_publisher = self.create_publisher(
            Image, 'yolo_results', 10, callback_group=self.MutuallyExclusive_cb_group
        )
        # 全局裁切參數
        self.CROP_PARAMS = {
            'center_crop': True,
            'width': 500,
            'height': 350,
            'offset_x': 0,
            'offset_y': 0
        }
        self.img_rgb_ros2 = self.rgb_img_
        # 使用 ReentrantCallbackGroup 建立 timer
        self.timer_cb_group = ReentrantCallbackGroup()
        self._result_img_fixed = None  # 偵測到後固定顯示的結果圖


    def crop_image(self, image, crop_params):
        """
        裁切圖片
        """
        if isinstance(crop_params, dict) and 'center_crop' in crop_params:
            h, w = image.shape[:2]
            crop_w = crop_params['width']
            crop_h = crop_params['height']
            offset_x = crop_params.get('offset_x', 0)
            offset_y = crop_params.get('offset_y', 0)
            center_x = w // 2
            center_y = h // 2
            x = center_x - crop_w // 2 + offset_x
            y = center_y - crop_h // 2 + offset_y
            x = max(0, min(x, w - crop_w))
            y = max(0, min(y, h - crop_h))
            return image[y:y+crop_h, x:x+crop_w]
        elif isinstance(crop_params, dict):
            x, y, w, h = crop_params['x'], crop_params['y'], crop_params['width'], crop_params['height']
        else:
            x, y, w, h = crop_params
        return image[y:y+h, x:x+w]

    def initialize_model(self) -> bool:
        self.get_logger().info("Yolo 模型初始化完成")
        return True

    def pixel_to_camera(self, u, v, depth, K):
        """
        將像素座標 (u, v) 及深度轉換為相機座標 (X, Y, Z)
        K: 3x3 內部參數矩陣
        """
        fx, fy = K[0,0], K[1,1]
        cx, cy = K[0,2], K[1,2]
        X = (u - cx) * depth / fx
        Y = (v - cy) * depth / fy
        Z = depth
        return X, Y, Z

    def perform_inference(self, processed_inputs: Dict[str, Any]) -> Dict[str, Any]:
        rgb_ok = hasattr(self, 'rgb_img_') and self.rgb_img_ is not None
        depth_ok = hasattr(self, 'depth_img_') and self.depth_img_ is not None
        if rgb_ok:
            try:
                rgb_shape = self.rgb_img_.shape
                rgb_ok = len(rgb_shape) == 3 and rgb_shape[0] > 0 and rgb_shape[1] > 0
            except:
                rgb_ok = False
        if depth_ok:
            try:
                depth_shape = self.depth_img_.shape
                depth_ok = len(depth_shape) == 2 and depth_shape[0] > 0 and depth_shape[1] > 0
            except:
                depth_ok = False
        self.input_rgb = self.rgb_img_.copy()
        self.input_depth = self.depth_img_.copy()
        self.input_depth[self.input_depth > 1] = 1
        cropped_rgb = self.crop_image(self.input_rgb, self.CROP_PARAMS) if rgb_ok else None
        self.results = self.model(cropped_rgb, conf=0.2, task='obb', single_cls=True) if cropped_rgb is not None else []
        # 相機內部參數
        K = np.array([
            [924.07073975, 0.0, 643.87634277],
            [0.0, 921.46142578, 346.78930664],
            [0.0, 0.0, 1.0]
        ])
        result_pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        detection_found = False  # 標記是否有偵測結果

        for result in self.results:
            xywhr = result.obb.xywhr
            confs = result.obb.conf
            if len(confs) > 0:
                max_idx = confs.argmax()
                xywhr_item = xywhr[max_idx]
                conf = confs[max_idx]
                cx, cy, w, h, r = xywhr_item.cpu().numpy() if hasattr(xywhr_item, 'cpu') else xywhr_item
                crop_w = self.CROP_PARAMS['width']
                crop_h = self.CROP_PARAMS['height']

                # 使用與 crop_image 相同的計算邏輯
                img_h, img_w = self.rgb_img_.shape[:2]
                center_x = img_w // 2
                center_y = img_h // 2
                crop_start_x = center_x - crop_w // 2 + self.CROP_PARAMS.get('offset_x', 0)
                crop_start_y = center_y - crop_h // 2 + self.CROP_PARAMS.get('offset_y', 0)
                # 確保裁切區域在圖像範圍內
                crop_start_x = max(0, min(crop_start_x, img_w - crop_w))
                crop_start_y = max(0, min(crop_start_y, img_h - crop_h))

                self.get_logger().info(f"偵測到物體，中心點: ({cx}, {cy}), crop_start_x: {crop_start_x}, crop_start_y: {crop_start_y}")

                cx_orig = cx + crop_start_x
                cy_orig = cy + crop_start_y

                # 確保計算出的座標在圖像範圍內
                depth_h, depth_w = self.input_depth.shape[:2]
                cx_orig = max(0, min(cx_orig, depth_w - 1))
                cy_orig = max(0, min(cy_orig, depth_h - 1))

                self.get_logger().info(f"偵測到物體，中心點: ({cx_orig}, {cy_orig}), 寬度: {w}, 長度: {h}, 旋轉角度: {r}, 信心度: {conf:.2f}")

                box = cv2.boxPoints(((float(cx_orig), float(cy_orig)), (float(2.0*w), float(2.0*h)), float(r)*180/pi))
                box_int = box.astype(np.int32)
                mask = np.zeros(self.input_depth.shape, dtype=np.uint8)
                cv2.fillPoly(mask, [box_int], 1)

                background_depth = np.max(self.input_depth[mask>0])
                foreground_depth = self.input_depth[int(cy_orig), int(cx_orig)]  # 深度圖像是 [height, width] 格式
                self.get_logger().info(f"foreground_depth: {foreground_depth}")
                self.get_logger().info(f"background_depth: {background_depth}")
                threshold = (foreground_depth + background_depth) / 2
                processed_mask_A = np.zeros_like(self.input_depth)
                processed_mask_B = np.zeros_like(self.input_depth)
                processed_mask_A[mask > 0] = 1
                processed_mask_B[self.input_depth < threshold] = 1
                processed_mask = cv2.bitwise_and(processed_mask_A, processed_mask_B)
                processed_mask = cv2.normalize(processed_mask, None, 0, 255, cv2.NORM_MINMAX)
                processed_mask = processed_mask.astype(np.uint8)

                cv2.imwrite('processed_mask.png', cv2.normalize(self.input_depth, None, 0, 255, cv2.NORM_MINMAX))
                cv2.imwrite('processed_mask.png', processed_mask)

                contours, _ = cv2.findContours(processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                max_contour = max(contours, key=cv2.contourArea)

                # 將最大輪廓繪製到空白圖像並儲存
                contour_img = np.zeros_like(self.input_rgb)
                cv2.drawContours(contour_img, [max_contour], -1, (0, 255, 0), 2)
                cv2.imwrite('max_contour.png', contour_img)
                (cx_orig, cy_orig), (w, h), r = cv2.minAreaRect(max_contour)

                r_p = r * pi / 180  # 將角度轉換為弧度

                if w > h:
                    r_p = r_p + pi / 2
                else:
                    pass

                if r_p> pi / 2*3:
                    r_p -= pi
                elif r_p < pi / 2:
                    r_p += pi

                self.get_logger().info(f"r: {r}, r_p: {r_p}")
                depth_val = float(self.depth_img_[int(cy_orig), int(cx_orig)])
                X, Y, Z = self.pixel_to_camera(cx_orig, cy_orig, depth_val, K)
                result_pose = [float(X), float(Y), float(Z), 0.0, 0.0, float(r_p)]
                self.get_logger().info(f"result_pose: {result_pose}")
                box = cv2.boxPoints(((float(cx_orig), float(cy_orig)), (float(w), float(h)), float(r)))
                box = box.astype(int)
                result_img = self.input_rgb.copy()
                cv2.drawContours(result_img, [box], 0, (0, 255, 0), 2)
                # 標記找到偵測結果並保存結果圖片
                detection_found = True
                detection_result_img = result_img
                break  # 找到第一個結果就停止

        # 統一處理圖片發布：有偵測結果發布偵測圖，沒有就發布原始圖
        if detection_found:
            img_rgb = cv2.cvtColor(detection_result_img, cv2.COLOR_BGR2RGB)
            self._result_img_fixed = self.cv_bridge.cv2_to_imgmsg(img_rgb, encoding="rgb8")
        elif rgb_ok:
            img_rgb = cv2.cvtColor(self.input_rgb, cv2.COLOR_BGR2RGB)
            self._result_img_fixed = self.cv_bridge.cv2_to_imgmsg(img_rgb, encoding="rgb8")
        all_ok = rgb_ok and depth_ok
        return {
            "success": all_ok,
            "result_pose": result_pose
        }

    def timer_callback(self):
        """
        定時回調函數，穩定顯示 rqt 圖片
        """
        if self._result_img_fixed is not None:
            self.result_publisher.publish(self._result_img_fixed)

def main():
    rclpy.init()
    node = YoloV10OBBInferenceNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
