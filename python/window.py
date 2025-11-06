import cv2

class Window:
    def __init__(self, window_name = ""):
        
        # 初始化window
        self.window = window_name
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 1920, 1080)  # 设置合适的窗口大小
        cv2.moveWindow(self.window, 50, 100)
    
    # 在指定window上显示frame
    def show(self,frame):
        try:
            cv2.imshow(self.window,frame)
                
        except Exception as e:
            print(f"显示视频帧时出错: {e}")

    