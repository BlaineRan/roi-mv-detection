import os
import time
import cv2
from python.processor import Processor
from python.camera_cv import CameraCV
from python.camera_av import CameraAV
from python.window import Window


class App:
    def __init__(self):
        # 默认使用 OpenCV 读视频；如需 AV，切换为 CameraAV
        # self.camera_stream = CameraCV()
        self.camera_stream = CameraAV()

        # 记录当前流类型，便于选择处理流程
        self.stream_type = "AV" if isinstance(self.camera_stream, CameraAV) else "CV"
        self.ai_processor = Processor()
        self.frame_count = 0
        self.last_time = 0
        self.cur_fps = 0

    def run(self):
        # 读取输入文件路径
        file_source = input("\n请输入文件路径")

        # 打开视频源（CV 或 AV）
        self.camera_stream.open_video_source(file_source)
        processed_window = Window("processed frame")
        origin_window = Window("orgin frame")

        # 输出目录
        output_dir_processed = "output_processed"
        output_dir_origin = "output_origin"

        # 存下 origin 和 processed 两种帧，方便对比
        if not os.path.exists(output_dir_processed):
            os.makedirs(output_dir_processed)
        if not os.path.exists(output_dir_origin):
            os.makedirs(output_dir_origin)

        # 用于统计精度
        accuracy_sum = 0
        frame_count = 0

        self.last_time = time.time()
        while self.camera_stream.running:
            cur_time = time.time()
            time_diff = cur_time - self.last_time

            # 统计实时 FPS（每秒更新一次）
            if time_diff >= 1.0:
                self.cur_fps = self.frame_count / time_diff
                self.last_time = cur_time
                self.frame_count = 0
                print(f"当前帧率为: {self.cur_fps:.4f}")

            frame = self.camera_stream.get_frame()

            # 注意：frame 可能是 numpy.ndarray，必须用 is None 判断
            if frame is None:
                self.camera_stream.running = False
                self.camera_stream.close()
                break

            # 根据流类型选择处理逻辑
            if self.stream_type == "AV":
                processed_frame, origin_frame, accuracy = self.ai_processor.process_frame_av(frame)
            else:
                processed_frame, origin_frame, accuracy = self.ai_processor.process_frame_cv(frame)

            # 更新统计信息
            frame_count = frame_count + 1
            accuracy_sum += accuracy
            cur_time = int(time.time())

            # 每隔 10 帧写一次文件
            if frame_count % 10 == 0:
                filename_processed = os.path.join(output_dir_processed, f"frame_{cur_time}.jpg")
                filename_origin = os.path.join(output_dir_origin, f"frame_{cur_time}.jpg")

                cv2.imwrite(filename_processed, processed_frame)
                cv2.imwrite(filename_origin, origin_frame)

            processed_window.show(processed_frame)
            origin_window.show(origin_frame)

            # 检测键盘输入，按 ESC 退出
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC 键
                self.camera_stream.running = False
                break

            self.frame_count = self.frame_count + 1

        # 输出平均精度
        if frame_count > 0:
            print(f"平均精度为: {accuracy_sum / frame_count:.4f}")
        else:
            print("未处理到有效帧")
