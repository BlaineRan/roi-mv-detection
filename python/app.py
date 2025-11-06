import os
import time
import cv2
from python.processor import Processor
from python.camera_cv import CameraCV
from python.camera_av import CameraAV
from python.window import Window


class App:
    def __init__(self):
        # self.camera_stream = CameraCV()
        self.camera_stream = CameraAV()

        self.stream_type = "AV"
        self.ai_processor = Processor()
        self.frame_count = 0
        self.last_time = 0
        self.cur_fps = 0
    
    def run(self):
        file_source = input("\n请输入文件路径")

        # 打开视频流 CV或AV       
        self.camera_stream.open_video_source(file_source)
        window = Window("processed frame")

        
        output_dir_processed = "output_processed"
        output_dir_origin = "output_origin"

        # 存下origin和processed两种帧，以便对比尺寸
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
            # print(f"cur_time: {cur_time}; last_time: {self.last_time}; time_diff: {time_diff}")

            if time_diff >= 1.0:
                self.cur_fps = self.frame_count / time_diff
                self.last_time = cur_time
                self.frame_count = 0
                print(f"目前帧率为: {self.cur_fps:.4f}")

            
            frame = self.camera_stream.get_frame()

            start = time.time()
           
            processed_frame,accuracy = self.ai_processor.process_frame_av(frame,25,45)
            end = time.time()        
            # print(f"roi耗时: {end - start:.4f} 秒")            
            # 更新统计信息
            frame_count = frame_count + 1
            accuracy_sum += accuracy
            cur_time = int(time.time())

            # 每隔10帧写一次文件
            if frame_count % 10 == 0:
                filename_processed = os.path.join(output_dir_processed, f"frame_{cur_time}.jpg")
                filename_origin = os.path.join(output_dir_origin, f"frame_{cur_time}.jpg")

                cv2.imwrite(filename_processed,processed_frame)
                # cv2.imwrite(filename_origin,frame)

            window.show(processed_frame)

            # 检测键盘输入，按ESC键退出
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC键
                self.camera_stream.running = False
                break
            
            self.frame_count = self.frame_count + 1
        print(f"平均精度为{accuracy_sum/frame_count:.4f}")
