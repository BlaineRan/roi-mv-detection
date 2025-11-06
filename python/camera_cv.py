import time
import cv2
import av
from enum import Enum

class CameraCV:
    def __init__(self,resolution=(640, 480)):
        self.source = None
        self.video = None
        self.source_type = "File" # 默认输入视频文件
        self.running = False
        self.frame_count = 0
        self.last_time = 0
        self.resolution = resolution

    def open_video_source(self,file_source):
        self.source = file_source
        try:
            # 暂时先做文件输入
            self.video = cv2.VideoCapture(self.source)
            print(f"成功识别视频源")

            # 设置分辨率
            if self.resolution:
                self.video.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

            # 检查是否成功打开
            if not self.video.isOpened():
                raise IOError(f"无法打开视频源")

            # 读取一帧测试是否正常工作
            ret, _ = self.video.read()
            if not ret:
                raise IOError(f"无法读取视频源")
            
            # 恢复到第0帧
            self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            self.running = True
            return True

        except Exception as e:
            print(f"{e}")
            if self.video is not None:
                self.video.release()
                self.video = None

            return False
        

    def get_frame(self):
        

        if not self.running or self.video is None or not self.video.isOpened():
            return None

        try:
            ret, frame = self.video.read()
            # 成功读取一帧
            if ret:
                return frame
            else:
                # ret为False时，说明读到最后一帧，关闭视频流
                self.stop()
                return None
        except Exception as e:
            print(f"获取视频帧失败: {e}")
            return None

    def get_frame_av(self):
        pass 

    # 关闭视频流
    def stop(self):
        self.running = False
        if self.video:
            self.video.release()
            self.video = None
        