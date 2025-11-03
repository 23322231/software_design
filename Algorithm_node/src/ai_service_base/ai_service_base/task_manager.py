#!/usr/bin/env python3

import uuid
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from threading import Lock
import time

@dataclass
class InferenceTask:
    """封裝單次推理任務的所有數據"""
    task_id: str
    processed_inputs: Dict[str, Any] = field(default_factory=dict)
    inference_results: Dict[str, Any] = field(default_factory=dict)
    created_time: float = field(default_factory=time.time)
    is_completed: bool = False

class TaskManager:
    """管理推理任務的生命週期"""
    def __init__(self, max_tasks: int = 100, cleanup_interval: float = 3600):
        self._tasks: Dict[str, InferenceTask] = {}
        self._lock = Lock()
        self.max_tasks = max_tasks
        self.cleanup_interval = cleanup_interval  # 1小時清理一次舊任務

    def create_task(self, task_id: str) -> InferenceTask:
        with self._lock:
            # 如果任務數量過多，清理舊任務
            if len(self._tasks) >= self.max_tasks:
                self._cleanup_old_tasks()

            task = InferenceTask(task_id=task_id)
            self._tasks[task_id] = task
            return task

    def get_task(self, task_id: str) -> Optional[InferenceTask]:
        with self._lock:
            return self._tasks.get(task_id)

    def complete_task(self, task_id: str) -> Optional[InferenceTask]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                task.is_completed = True
            return self._tasks.pop(task_id, None)

    def _cleanup_old_tasks(self):
        """清理舊的未完成任務"""
        current_time = time.time()
        tasks_to_remove = []

        for task_id, task in self._tasks.items():
            if current_time - task.created_time > self.cleanup_interval:
                tasks_to_remove.append(task_id)

        for task_id in tasks_to_remove:
            self._tasks.pop(task_id, None)

        if tasks_to_remove:
            print(f"清理了 {len(tasks_to_remove)} 個舊任務")

    def get_task_count(self) -> int:
        with self._lock:
            return len(self._tasks)