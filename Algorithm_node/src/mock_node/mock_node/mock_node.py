#!/usr/bin/env python3
"""
超級簡化的 Mock 推理節點
"""

import time
import random
from typing import Dict, Any

import rclpy
from ai_service_base import ROS2InferenceServiceNodeV2

class MockInferenceNode(ROS2InferenceServiceNodeV2):
    """超級簡化的 Mock 推理節點"""

    def __init__(self, node_name: str = 'mock_inference_node'):
        super().__init__(node_name)
        self._is_model_initialized = self.initialize_model()
        self.get_logger().info(f"Mock 推理節點已啟動")

    def initialize_model(self) -> bool:
        """初始化模型"""
        self.get_logger().info("Mock 模型初始化完成")
        return True

    def perform_inference(self, processed_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """處理推理請求 - 檢查基類的感測器資料"""

        # 檢查基類中的感測器資料
        rgb_ok = hasattr(self, 'rgb_img_') and self.rgb_img_ is not None
        depth_ok = hasattr(self, 'depth_img_') and self.depth_img_ is not None
        pc_ok = hasattr(self, 'ptcloud_data_') and self.ptcloud_data_ is not None

        # 檢查資料大小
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

        if pc_ok:
            try:
                pc_ok = len(self.ptcloud_data_) > 0
            except:
                pc_ok = False

        # 記錄檢查結果
        self.get_logger().info(f"感測器資料檢查: RGB={rgb_ok}, 深度={depth_ok}, 點雲={pc_ok}")

        # 模擬處理時間
        time.sleep(0.1)

        # 根據接口規格返回結果
        all_ok = rgb_ok and depth_ok and pc_ok

        return {
            "success": all_ok,
            "result_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] if all_ok else [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }

    def cleanup_model(self):
        """清理模型資源"""
        self.get_logger().info("Mock 模型清理完成")

def main(args=None):
    """主函數"""
    rclpy.init(args=args)

    try:
        node = MockInferenceNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()
