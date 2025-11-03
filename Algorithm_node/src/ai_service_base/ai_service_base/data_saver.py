#!/usr/bin/env python3

from abc import ABC, abstractmethod
from pathlib import Path
import cv2
import numpy as np
from typing import Any, Dict

class DataSaver(ABC):
    @abstractmethod
    def save(self, data: Any, filepath: Path) -> bool:
        pass

class ImageSaver(DataSaver):
    def save(self, data: np.ndarray, filepath: Path) -> bool:
        try:
            cv2.imwrite(str(filepath), data)
            return True
        except Exception:
            return False

class NumpySaver(DataSaver):
    def save(self, data: np.ndarray, filepath: Path) -> bool:
        try:
            np.savez_compressed(filepath, data=data)
            return True
        except Exception:
            return False

class TextSaver(DataSaver):
    """儲存文字數據"""
    def save(self, data: str, filepath: Path) -> bool:
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(data)
            return True
        except Exception:
            return False

class CSVSaver(DataSaver):
    """儲存姿態等數值數據為 CSV"""
    def save(self, data: np.ndarray, filepath: Path) -> bool:
        try:
            np.savetxt(filepath, data, delimiter=',')
            return True
        except Exception:
            return False

class DataStorageManager:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # 為每種數據類型創建子目錄
        self.subdirs = ['rgb', 'depth', 'point_cloud_xyz', 'point_cloud_rgb', 'text', 'pose_t2c']
        for subdir in self.subdirs:
            (self.base_dir / subdir).mkdir(exist_ok=True)

        # 數據儲存器映射
        self.savers = {
            'rgb': ImageSaver(),
            'depth': NumpySaver(),
            'point_cloud_xyz': NumpySaver(),
            'point_cloud_rgb': NumpySaver(),
            'text': TextSaver(),
            'pose_t2c': CSVSaver(),  # 或其他姿態相關數據
        }

        # 檔案副檔名映射
        self.extensions = {
            'rgb': '.png',
            'depth': '.npz',
            'point_cloud_xyz': '.npz',
            'point_cloud_rgb': '.npz',
            'text': '.txt',
            'pose_t2c': '.csv',
        }

    def save_task_data(self, task):
        """儲存任務的所有數據"""
        # 合併所有要儲存的數據
        all_data = {**task.processed_inputs, **task.inference_results}

        for data_type, data in all_data.items():
            if data_type in self.savers and data is not None:
                self._save_single_data(data_type, data, task.task_id)

    def _save_single_data(self, data_type: str, data: Any, task_id: str):
        """儲存單個數據項目"""
        try:
            subdir = self.base_dir / data_type
            extension = self.extensions.get(data_type, '.dat')
            filename = f"{task_id}{extension}"
            filepath = subdir / filename

            success = self.savers[data_type].save(data, filepath)
            if success:
                print(f"已儲存 {data_type}: {filepath}")
            else:
                print(f"儲存失敗 {data_type}: {filepath}")

        except Exception as e:
            print(f"儲存 {data_type} 時發生錯誤: {e}")