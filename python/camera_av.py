import av

class CameraAV:
    
    def __init__(self):
        self.source = None
        self.container = None
        self.stream = None
        self.frame_generator = None
        self.running = False
        self.frame_count = 0
        self.last_time = 0
            
    def open_video_source(self,file_source):
        self.source = file_source

        self.container = av.open(self.source)
        print(f"成功识别视频源")

        self.stream = self.container.streams.video[0]
        self.stream.codec_context.options['flags2'] = '+export_mvs'
        self.frame_generator = self.container.decode(self.stream)

        self.running = True

    def get_frame(self):
        """返回下一帧。如果视频结束则返回 None。"""
        try:
            frame = next(self.frame_generator)
            return frame
        except StopIteration:
            return None
        
    def close(self):
        self.container.close()
        self.running = False