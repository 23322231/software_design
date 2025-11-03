#!/usr/bin/env python3
from rclpy.node import Node
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path
from datetime import datetime as dt
import numpy as np
import ros2_numpy as rnp
from typing import Tuple
from ai_interfaces.srv import Infer, Success
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String as RosString
from cv_bridge import CvBridge
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, \
								ReentrantCallbackGroup



from .task_manager import TaskManager, InferenceTask
from .data_saver import DataStorageManager
import pytz

#TODO: 引入 hdf5py 或其他數據儲存庫

class ROS2InferenceServiceNodeV2(Node, ABC):
    """簡化版的 ROS2 AI 推理服務節點"""

    def __init__(self, node_name: str):
        super().__init__(node_name)
        self.cv_bridge = CvBridge()
        self.rgb_img_ = None
        self.depth_img_ = None
        self.ptcloud_data_ = None

        # 初始化核心組件
        self._set_callback_group()
        self._setup_parameters()
        self._setup_storage()
        self._set_subscriber()
        self._set_publisher()
        self._setup_services()
        self.timer = self.create_timer(1.0, self.timer_callback, callback_group=self.Reentrant_cb_group)
        self.results_image_msg = Image()
        # 任務管理器
        self.task_manager = TaskManager()

        self.get_logger().info(f"推理服務節點 '{node_name}' 已初始化")

    def _set_callback_group(self):# ok
        self.MutuallyExclusive_cb_group = MutuallyExclusiveCallbackGroup()
        self.Reentrant_cb_group = ReentrantCallbackGroup()

    def timer_callback(self):
        self.inference_results_publisher.publish(self.results_image_msg)

    def _setup_parameters(self):
        """設置 ROS 參數"""
        self.declare_parameter('model_path', '')
        self.declare_parameter('inference_device', 'gpu')
        self._model_path = self.get_parameter('model_path').value
        self._inference_device = self.get_parameter('inference_device').value
        self._is_model_initialized = False

    def _setup_storage(self):
        """設置數據儲存"""
        tz = pytz.timezone('Asia/Taipei')
        timestamp = dt.now(tz).strftime('%Y%m%d_%H%M%S')
        storage_dir = Path('/workspaces/AI_Robot_ws/Data') / self.get_name() / timestamp
        self.storage_manager = DataStorageManager(storage_dir)
        self.get_logger().info(f"數據將儲存至: {storage_dir}")

    def _set_subscriber(self):
        self.realsense_rgb_subscription = self.create_subscription(
            Image,
            "arm/camera/realsense_camera/color/image_raw",
            self.realsense_rgb_callback,
            10,
            callback_group=self.Reentrant_cb_group
        )
        self.realsense_depth_subscription = self.create_subscription(
            Image,
            "arm/camera/realsense_camera/aligned_depth_to_color/image_raw",
            self.realsense_depth_callback,
            10,
            callback_group=self.Reentrant_cb_group
        )
        self.realsense_ptcloud_subscription = self.create_subscription(
            PointCloud2,
            "arm/camera/realsense_camera/depth/color/points",
            self.realsense_ptcloud_callback,
            10,
            callback_group=self.Reentrant_cb_group
        )

    def _set_publisher(self):#ok
        self.inference_results_publisher = self.create_publisher(
            Image,
            "inference_results",
            10,
            callback_group=self.Reentrant_cb_group
        )

    def _setup_services(self):
        """設置 ROS 服務"""
        self.create_service(Infer, "ai_inference", self._handle_inference_request)
        self.create_service(Success, 'report_success', self._handle_success_request)

    def _handle_inference_request(self, request: Infer.Request, response: Infer.Response) -> Infer.Response:
        """處理推理請求"""
        self.get_logger().info(f"收到推理請求，Task ID: {request.task_id}")

        try:
            # 檢查模型是否已初始化
            if not self._is_model_initialized:
                response.success = False
                self.get_logger().error("模型尚未初始化")
                return response

            # 創建新任務
            task = self.task_manager.create_task(request.task_id)

            # 直接使用內部已處理的感測器數據
            self._collect_internal_sensor_data(task, request.text_input)

            # 檢查是否有有效輸入
            if not task.processed_inputs:
                response.success = False
                self.get_logger().warn("沒有有效的輸入數據")
                return response

            # 執行推理
            results = self.perform_inference(task.processed_inputs)
            task.inference_results = results

            # 填充回應
            self._fill_response(response, results)

            # 如果推理結果沒有設置 success，則預設為 True
            if 'success' not in results:
                response.success = True

            self.get_logger().info(f"推理完成，Task ID: {request.task_id}")

        except Exception as e:
            self.get_logger().error(f"推理失敗: {e}")
            response.success = False
            # 清理失敗的任務
            self.task_manager.complete_task(request.task_id)

        return response

    def _collect_internal_sensor_data(self, task: InferenceTask, text_input: str):
        """收集內部已處理的感測器數據"""

        # 直接使用 RGB 圖像（已經是 numpy array）
        if hasattr(self, 'rgb_img_') and self.rgb_img_ is not None:
            task.processed_inputs['rgb_image'] = self.rgb_img_

        # 直接使用深度圖像（已經正規化）
        if hasattr(self, 'depth_img_') and self.depth_img_ is not None:
            task.processed_inputs['depth_image'] = self.depth_img_

        # 處理點雲數據（需要從結構化陣列提取 XYZ 和 RGB）
        if hasattr(self, 'ptcloud_data_') and self.ptcloud_data_ is not None:
            xyz_data, rgb_data = self._extract_pointcloud_data(self.ptcloud_data_)
            if xyz_data is not None:
                task.processed_inputs['point_cloud_xyz'] = xyz_data
            if rgb_data is not None:
                task.processed_inputs['point_cloud_rgb'] = rgb_data

        # 處理文字輸入
        if text_input and text_input.strip():
            task.processed_inputs['text'] = text_input.strip()

    def _extract_pointcloud_data(self, pc_array) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """從結構化點雲陣列提取 XYZ 和 RGB 數據"""
        try:
            # 提取 XYZ 座標
            xyz_data = np.stack([pc_array['x'], pc_array['y'], pc_array['z']], axis=-1)

            # 提取 RGB 數據（如果存在）
            rgb_data = None
            if 'rgb' in pc_array.dtype.names:
                rgb_floats = pc_array['rgb'].view(np.float32)
                rgb_uint32 = rgb_floats.view(np.uint32)
                r = (rgb_uint32 >> 16) & 255
                g = (rgb_uint32 >> 8) & 255
                b = rgb_uint32 & 255
                rgb_data = np.stack([r, g, b], axis=-1).astype(np.uint8)

            return xyz_data, rgb_data
        except Exception as e:
            self.get_logger().error(f'提取點雲數據失敗: {e}')
            return None, None

    def realsense_rgb_callback(self, msg: Image): #ok
        try:
            self.rgb_img_ = self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f'Error in RGB image callback: {e}')

    def realsense_depth_callback(self, msg: Image): #ok
        try:
            self.depth_img_ = self.cv_bridge.imgmsg_to_cv2(msg, "32FC1")
            self.depth_img_ /= 1000.0
        except Exception as e:
            self.get_logger().error(f'Error in depth image callback: {e}')

    def realsense_ptcloud_callback(self, msg: PointCloud2): #ok
        try:
            self.ptcloud_data_ = rnp.numpify(msg)
        except Exception as e:
            self.get_logger().error(f'Error in PointCloud2 callback: {e}')

    def _fill_response(self, response: Infer.Response, results: Dict[str, Any]):
        """填充回應數據"""
        for key, value in results.items():
            if hasattr(response, key):
                setattr(response, key, value)
                self.get_logger().debug(f"設置回應欄位: {key}")

    def _handle_success_request(self, request: Success.Request, response: Success.Response) -> Success.Response:
        """處理成功回報請求"""
        self.get_logger().info(f"收到動作結果回報，Task ID: {request.task_id}, Status: {request.gripper_status_code}")

        try:
            task = self.task_manager.get_task(request.task_id)
            if task is None:
                response.ok = False
                self.get_logger().warn(f"找不到任務 ID: {request.task_id}")
                return response

            # 將動作結果加入任務數據
            task.inference_results['action_success'] = request.gripper_status_code
            print(f"要存的資料：\n{task.inference_results}")
            # 儲存任務數據
            self.storage_manager.save_task_data(task)

            # 完成任務
            self.task_manager.complete_task(request.task_id)

            response.ok = True
            self.get_logger().info(f"任務 {request.task_id} 完成並已儲存數據")

        except Exception as e:
            self.get_logger().error(f"處理成功回報失敗: {e}")
            response.ok = False

        return response

    # 抽象方法保持不變
    @abstractmethod
    def initialize_model(self) -> bool:
        """子類必須實現的模型初始化方法"""
        pass

    @abstractmethod
    def perform_inference(self, processed_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """子類必須實現的推理方法"""
        pass

    def destroy_node(self):
        """節點清理"""
        self.get_logger().info(f"正在關閉推理服務節點: {self.get_name()}")
        super().destroy_node()