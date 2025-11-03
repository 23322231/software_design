def _execute_ai_action(self, scenario: str, repeat_times: int = 1):
    try:
        self.get_logger().info(f'開始執行 AI 動作: "{scenario}"，重複 {repeat_times} 次')
        counter = 0
        # <= 新增自動抓取 until finished 模式
        if repeat_times == -1:
            while True:
                if self.tm12_feedback and self.tm12_feedback.robot_error:
                    self.get_logger().warn('檢測到手臂錯誤，AI動作中止')
                    raise Exception('Robot error triggered')
                task_id = uuid.uuid4().hex
                self.get_logger().info(f'自動模式-第 {counter+1} 次抓取，任務 ID: {task_id}')
                self.robot_controller.move_to_pose(self.pose_take_photo_static)
                self.robot_controller.wait_for_arrival(self.pose_take_photo_static)
                time.sleep(1)
                gripper_pose = self.tm12_feedback.tool_pose
                ai_response = self._call_ai_inference(task_id)
                if ai_response is None or not getattr(ai_response, "success", False):
                    self.get_logger().info('未檢測到物體，自動結束')
                    if task_id:
                        self._report_success_to_ai(task_id, 0)
                    break  # <== 沒有物體時結束 while
                # 有物體繼續抓取
                object_pose_in_base = RobotPose.get_object_pose_in_base(
                    gripper_pose, ai_response.result_pose,
                    self.camera_config, self.hand_eye_config
                )
                success, status_code = self._pick_at_pose(object_pose_in_base, 1.0)
                if success:
                    self.get_logger().info(f'抓取成功，狀態碼: {status_code}')
                    self._report_success_to_ai(task_id, status_code)
                    self._place_at_pose(self.pick_place_config.default_place_pose)
                else:
                    self.get_logger().error(f'抓取失敗，狀態碼: {status_code}')
                    self._report_success_to_ai(task_id, status_code)
                counter += 1
                time.sleep(0.5)
            self.robot_controller.move_to_home()
        else:
            counter = 0
            while counter < repeat_times:
                # 這裡完全照舊
                # ...
                counter += 1
            self.robot_controller.move_to_home()
    except Exception as e:
        self.get_logger().error(f'AI動作失敗: {e}')
        self.robot_controller.move_to_home()
        raise
