import numpy as np
import cv2
from collections import defaultdict

def warp_multi_roi_by_median_fast(prev_mask, mv_data,
                                  min_overlap_ratio=0.10,
                                  min_mv_count=2,
                                  keep_if_no_mv=True):
    """
    高效版：
    1) 一次遍历 mv_data，把每条 MV 归属到“重叠最多且超过阈值”的 ROI 桶里
    2) 对每个 ROI 的桶里 MV 取中位数 (tx, ty)，整体 warpAffine 平移
    """
    if prev_mask is None or mv_data is None:
        return None

    H, W = prev_mask.shape
    num_labels, labels = cv2.connectedComponents((prev_mask > 0).astype(np.uint8), connectivity=4)
    if num_labels <= 1:
        return np.zeros_like(prev_mask)

    # 1) 预分桶：rid -> list of dx / dy
    roi_dx = defaultdict(list)
    roi_dy = defaultdict(list)

    for mv in mv_data:
        # 只用前向（因果）预测
        if getattr(mv, "source", 1) != 1:
            continue

        # 由于宏块大小固定，防止边缘越界
        sx1 = max(0, mv.src_x)
        sy1 = max(0, mv.src_y)
        sx2 = min(W, mv.src_x + mv.w)
        sy2 = min(H, mv.src_y + mv.h)

        # 取当前mv的宏块区域
        patch = labels[sy1:sy2, sx1:sx2]
        if patch.size == 0:
            continue

        # 找到与哪个 ROI 重叠最多
        counts = np.bincount(patch.ravel(), minlength=num_labels)
        # 忽略背景
        counts[0] = 0  
        # 取像素最多的标签
        rid = int(counts.argmax())
        # 取这个最多的区域下有多少像素
        pix_in_roi = int(counts[rid])

        # 由于已经将counts[0]设为0，rid == 0唯一的情况就是全是背景
        if rid == 0 or pix_in_roi == 0:
            continue
                
        overlap = pix_in_roi / float(patch.size)
        if overlap < min_overlap_ratio:
            continue

        # 记录该 ROI 的位移（像素）
        roi_dx[rid].append(mv.motion_x / 8.0)
        roi_dy[rid].append(mv.motion_y / 8.0)

    # 2) 按 ROI 整体平移
    new_mask = np.zeros_like(prev_mask)
    for rid in range(1, num_labels):
        roi_mask = (labels == rid).astype(np.uint8) * 255
        dx_list, dy_list = roi_dx.get(rid, []), roi_dy.get(rid, [])

        if len(dx_list) >= min_mv_count:
            tx, ty = float(np.median(dx_list)), float(np.median(dy_list))
            M = np.array([[1, 0, tx],
                          [0, 1, ty]], dtype=np.float32)
            warped_roi = cv2.warpAffine(roi_mask, M, (W, H),
                                        flags=cv2.INTER_NEAREST, borderValue=0)
            
            # 最大值合成，可以看作不会超过最大值的矩阵加法
            new_mask = np.maximum(new_mask, warped_roi)
        else:
            if keep_if_no_mv:
                new_mask = np.maximum(new_mask, roi_mask)

    return new_mask
