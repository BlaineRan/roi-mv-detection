import time
import math
import numpy as np
import torch, cv2
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor

class Roi:
    def __init__(self,x1,y1,x2,y2,lable,score):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.lable = lable
        self.score = score

class Processor:
    def __init__(self):
        # 加载COCO预训练模型
        # 设置device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = fasterrcnn_resnet50_fpn(weights="DEFAULT").to(self.device).eval()
        
        self.last_mask = None
        self.last_rois = []
        # self._invalidate_mask_cache()

        self.is_first = True

        self.height = 1080
        self.width = 1920

    def process_frame_cv(self,frame,roi_qp,non_roi_qp):
        # 获取图像尺寸
        height, width, _ = frame.shape
        self.height = height
        self.width = width  

        cur_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        infer_frame = frame.copy()
        high_frame = frame
        # 第一次，不压缩
        if self.is_first:
            self.is_first = False
        # 不是第一次，则进行压缩
        else:
            # 压缩
            # 初始化掩码图像，用于标记ROI区域
            infer_frame = self.simulate_encoding(frame.copy(),self.last_mask,roi_qp,non_roi_qp)

        # 转换为rgb
        frame_rgb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
        high_frame_rgb = cv2.cvtColor(high_frame, cv2.COLOR_BGR2RGB)

        tensor = to_tensor(frame_rgb).to(self.device)
        tensor_high = to_tensor(high_frame_rgb).to(self.device)
        # 前向推理
        with torch.no_grad():
            result = self.model([tensor])[0]   # dict: boxes[N,4], labels[N], scores[N]
            result_high = self.model([tensor_high])[0]
        
        score_thr = 0.5
        boxes = result["boxes"].cpu().numpy()
        labels = result["labels"].cpu().numpy()
        scores = result["scores"].cpu().numpy()
        count = 0

        for (x1, y1, x2, y2), lab, sc in zip(boxes, labels, scores):
            # 超过阈值就跳过
            if sc < score_thr: 
                continue
            
            # 画检测框
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(infer_frame, p1, p2, (0, 255, 0), 2)
            cv2.putText(infer_frame, f"id:{lab} {sc:.2f}", (p1[0], max(p1[1]-5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 更新mask信息
            cv2.rectangle(cur_mask, p1, p2, 255, -1)  # 填充ROI区域
            count = count + 1

        # 记录当前mask，为下一帧roi区域压缩做准备
        self.last_mask = cur_mask

        # 统计high的结果
        scores_high = result_high["scores"].cpu()
        keep = (scores_high > score_thr).sum().item()
        accuracy = count/keep
        print(f"识别到了{count}个结果,精度为{accuracy}")
        return infer_frame,accuracy

                
    def process_frame_av(self,frame,roi_qp,non_roi_qp):
        start_time = time.time()
        
        # 获取图像尺寸
        height = frame.height
        width = frame.width
        self.height = height
        self.width = width  

        cur_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        
        # 获取mv_data
        mv_data = self.get_motion_vector(frame)

        infer_frame = frame.to_ndarray(format='bgr24')
        high_frame = infer_frame.copy()

        pre_time = time.time() - start_time
        mask_time = pre_time
        infer_time = mask_time
        # 第一次，不压缩
        if self.is_first:
            self.is_first = False
        # 不是第一次，则进行压缩
        else: 
            # 根据mv计算新掩码
            new_mask = self.get_mask_from_motion(mv_data=mv_data,
                                                min_overlap_ratio=0.3)  
            mask_time = time.time() - pre_time - start_time
                 
            # 压缩
            infer_frame = self.simulate_encoding(infer_frame.copy(),new_mask,roi_qp,non_roi_qp)
            
        
        # 清空last_rois
        self.last_rois = []

        # 转换为rgb
        frame_rgb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
        high_frame_rgb = cv2.cvtColor(high_frame, cv2.COLOR_BGR2RGB)


        tensor = to_tensor(frame_rgb).to(self.device)
        tensor_high = to_tensor(high_frame_rgb).to(self.device)
        
        # 前向推理
        with torch.no_grad():
            result = self.model([tensor])[0]   # dict: boxes[N,4], labels[N], scores[N]
            result_high = self.model([tensor_high])[0]
            # result_high = result
        infer_time = time.time() - mask_time - pre_time - start_time        
        # print(f"推理耗时: {end - start:.4f} 秒")

        score_thr = 0.5
        boxes = result["boxes"].cpu().numpy()
        labels = result["labels"].cpu().numpy()
        scores = result["scores"].cpu().numpy()
        count = 0

        for (x1, y1, x2, y2), lab, sc in zip(boxes, labels, scores):
            # 超过阈值就跳过
            if sc < score_thr: 
                continue
            
            # 画检测框
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(infer_frame, p1, p2, (0, 255, 0), 2)
            cv2.putText(infer_frame, f"id:{lab} {sc:.2f}", (p1[0], max(p1[1]-5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 更新mask信息
            cv2.rectangle(cur_mask, p1, p2, 255, -1)  # 填充ROI区域
            
            # 更新last_rois
            self.last_rois.append(Roi(x1,y1,x2,y2,lab,sc))


            count = count + 1

        # 记录当前mask，为下一帧roi区域压缩做准备
        # self._set_last_mask(cur_mask)
        self.last_mask = cur_mask
        # 统计high的结果
        scores_high = result_high["scores"].cpu()
        keep = (scores_high > score_thr).sum().item()
        accuracy = count/keep
        print(f"识别到了{count}个结果,精度为{accuracy:.4f}")
        roi_handle_time = time.time() - infer_time - mask_time - pre_time - start_time


        print(f"pre: {pre_time:.4f}; mask: {mask_time:.4f}; infer: {infer_time:.4f}; handle: {roi_handle_time:.4f}")
        return infer_frame,accuracy


    def get_motion_vector(self,frame):
        mv_data = frame.side_data.get('MOTION_VECTORS')
        return mv_data

    def get_mask_from_motion(self,mv_data,min_overlap_ratio = 0.3):

        if self.last_mask is None or mv_data is None:
            return self.last_mask
        
        height, width = self.last_mask.shape
                
        # connectivity=4表示认为四个方向为相邻(即不包含对角)
        # labels就是将mask中的255转换为编号的结果，0是背景
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            (self.last_mask > 0).astype(np.uint8), connectivity=4
        )
        
        # 因为背景也算一个类别，所以小于等于1就是没有roi了
        if num_labels <= 1:
            return np.zeros_like(self.last_mask)
        
        # 预分桶，记录每个roi的mv
        # 0是背景，所以要+1
        bucket_len = max(len(self.last_rois) + 1, num_labels)
        x_diffs = [[] for _ in range(bucket_len)]
        y_diffs = [[] for _ in range(bucket_len)]
        mv_counts = [0 for _ in range(bucket_len)]
        
        mv_count = 0
        
        for mv in mv_data:
            # 跳过没有mv或后向的mv
            if mv == None or mv.source != 1:
                continue
            
            # 取宏块的左上角和右下角
            # 由于宏块大小固定，防止边缘越界
            sx1 = max(0, mv.src_x)
            sy1 = max(0, mv.src_y)
            sx2 = min(width, mv.src_x + mv.w)
            sy2 = min(height, mv.src_y + mv.h)

            # 取当前mv的宏块区域
            patch = labels[sy1:sy2, sx1:sx2]
            if patch.size == 0:
                continue
            if patch.max() != 0 and mv_counts[patch.max()] >= 128:
                continue
            # 找到与哪个 ROI 重叠最多
            # 得到的counts中，键是编号，值是像素数量
            counts = np.bincount(patch.ravel(), minlength=num_labels)
            # 忽略背景
            counts[0] = 0  
            # 取像素最多的编号
            rid = int(counts.argmax())
            # if mv_counts[rid] >= 128:
            #     continue
            # 取这个最多的区域下有多少像素
            pix_in_roi = counts[rid]

            # 由于已经将counts[0]设为0，rid == 0唯一的情况就是全是背景
            if rid == 0 or pix_in_roi == 0:
                continue
            
            # 宏块与roi重叠百分比超过阈值就认为这个mv属于该roi
            overlap = pix_in_roi / float(patch.size)
            if overlap < min_overlap_ratio:
                continue

            # 记录该 ROI 的位移（像素）
            # 除8是因为mv.motion以1/8像素为单位
            # print(f"num_labels: {num_labels}, rid: {rid}")
            x_diffs[rid].append(mv.motion_x / 8.0)
            y_diffs[rid].append(mv.motion_y / 8.0)
            mv_counts[rid] = mv_counts[rid] + 1
            mv_count = mv_count + 1
        # print(f"mv_count: {mv_count}")
        # 按ROI平移
        new_mask_bool = np.zeros_like(self.last_mask, dtype=bool)

        for rid in range(1, num_labels):
            x, y, w, h, _ = stats[rid]
            if w == 0 or h == 0:
                continue
            
            # 取出当前的roi区域
            roi_patch = (labels[y:y + h, x:x + w] == rid)
            if not roi_patch.any():
                continue
            
            # 以中位数计算位移
            if len(x_diffs[rid]) > 0:
                tx = int(np.median(x_diffs[rid]))
                ty = int(np.median(y_diffs[rid]))
            else:
                tx = ty = 0

            # 计算目标区域对角点
            dst_x1 = max(0, x + tx)
            dst_y1 = max(0, y + ty)
            dst_x2 = min(width, x + tx + w)
            dst_y2 = min(height, y + ty + h)

            if dst_x1 >= dst_x2 or dst_y1 >= dst_y2:
                continue
            
            # 反推起始区域对角点
            src_x1 = dst_x1 - (x + tx)
            src_y1 = dst_y1 - (y + ty)
            src_x2 = src_x1 + (dst_x2 - dst_x1)
            src_y2 = src_y1 + (dst_y2 - dst_y1)

            # 计算
            roi_slice = roi_patch[src_y1:src_y2, src_x1:src_x2]
            if roi_slice.size == 0:
                continue

            new_mask_bool[dst_y1:dst_y2, dst_x1:dst_x2] |= roi_slice
                            
        return np.where(new_mask_bool, 255, 0).astype(self.last_mask.dtype)
   
    def simulate_encoding(self, original_frame, mask, roi_qp, non_roi_qp):
        """
        模拟不同区域使用不同QP值编码的效果
        
        Args:
            original_frame: 原始视频帧
            mask: ROI区域掩码
            roi_qp: ROI区域的QP值（低值=高质量）
            non_roi_qp: 非ROI区域的QP值（高值=低质量）
            
        Returns:
            差异化编码后的帧
        """
        # 转换QP值到JPEG质量参数（0-100，与QP值相反，值越大质量越高）
        roi_quality = max(5, min(100, int(100 - (roi_qp * 2.5))))
        non_roi_quality = max(5, min(100, int(100 - (non_roi_qp * 2.5))))
        
        # 处理ROI区域（高质量）
        roi_frame = original_frame.copy()
        # 编码ROI区域（使用高质量）
        _, roi_encoded = cv2.imencode('.jpg', roi_frame, [cv2.IMWRITE_JPEG_QUALITY, roi_quality])
        roi_decoded = cv2.imdecode(roi_encoded, cv2.IMREAD_COLOR)
        
        # 处理非ROI区域（低质量）
        non_roi_frame = original_frame.copy()
        # 编码非ROI区域（使用低质量）
        _, non_roi_encoded = cv2.imencode('.jpg', non_roi_frame, [cv2.IMWRITE_JPEG_QUALITY, non_roi_quality])
        non_roi_decoded = cv2.imdecode(non_roi_encoded, cv2.IMREAD_COLOR)
        
        # 合并两个区域
        # 将mask转换为适合合并的形式
        mask_3ch = cv2.merge([mask, mask, mask])
        
        # 使用mask合并两个不同质量的帧
        result = np.where(mask_3ch > 0, roi_decoded, non_roi_decoded)
        
        # 添加文本说明
        cv2.putText(result, f"ROI QP: {roi_qp}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(result, f"非ROI QP: {non_roi_qp}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        return result.astype(np.uint8)
