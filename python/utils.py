import numpy as np
import cv2


# 根据检测框更新 ROI mask
def fill_mask_from_boxes(mask, boxes, scores, score_thr=0.5):
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        if scores[i] < score_thr:
            continue
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(mask, p1, p2, 255, -1)


# 从 AV 帧中获取运动矢量数据
def get_motion_vector(frame):
    return frame.side_data.get("MOTION_VECTORS")


# 根据上一帧的 mask 和当前 MV，估算 ROI 在当前帧的 mask
# - 仅处理前向 MV (source == 1)
# - 利用连通域分割 ROI
def get_mask_from_motion(last_mask, last_rois, mv_data, min_overlap_ratio=0.3):
    if last_mask is None or mv_data is None:
        return last_mask

    height, width = last_mask.shape

    # 计算连通域
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (last_mask > 0).astype(np.uint8), connectivity=4
    )

    # 小于等于 1 表示没有 ROI
    if num_labels <= 1:
        return np.zeros_like(last_mask)

    # 为每个 ROI 预分桶存储 MV 偏移
    bucket_len = max(len(last_rois) + 1, num_labels)
    x_diffs = [[] for _ in range(bucket_len)]
    y_diffs = [[] for _ in range(bucket_len)]
    mv_counts = [0 for _ in range(bucket_len)]

    for mv in mv_data:
        # 跳过没有 MV 或后向 MV
        if mv is None or mv.source != 1:
            continue

        # 当前宏块范围（边界保护）
        sx1 = max(0, mv.src_x)
        sy1 = max(0, mv.src_y)
        sx2 = min(width, mv.src_x + mv.w)
        sy2 = min(height, mv.src_y + mv.h)

        # 控制每个 ROI 的 MV 数量上限：用宏块中心点对应的 ROI 判断
        cx = (sx1 + sx2) // 2
        cy = (sy1 + sy2) // 2
        center_rid = int(labels[cy, cx]) if 0 <= cy < height and 0 <= cx < width else 0
        if center_rid != 0 and mv_counts[center_rid] >= 16:
            continue

        patch = labels[sy1:sy2, sx1:sx2]
        if patch.size == 0:
            continue

        # 找到与当前宏块重叠最多的 ROI
        counts = np.bincount(patch.ravel(), minlength=num_labels)
        counts[0] = 0  # 忽略背景
        rid = int(counts.argmax())
        pix_in_roi = counts[rid]

        if rid == 0 or pix_in_roi == 0:
            continue

        overlap = pix_in_roi / float(patch.size)
        if overlap < min_overlap_ratio:
            continue

        # 记录该 ROI 的运动偏移（单位：像素）
        x_diffs[rid].append(mv.motion_x / 8.0)
        y_diffs[rid].append(mv.motion_y / 8.0)
        mv_counts[rid] = mv_counts[rid] + 1

    # 根据每个 ROI 的中位数平移 ROI
    new_mask_bool = np.zeros_like(last_mask, dtype=bool)

    for rid in range(1, num_labels):
        x, y, w, h, _ = stats[rid]
        if w == 0 or h == 0:
            continue

        roi_patch = (labels[y : y + h, x : x + w] == rid)
        if not roi_patch.any():
            continue

        # 以中位数作为位移
        if len(x_diffs[rid]) > 0:
            tx = int(np.median(x_diffs[rid]))
            ty = int(np.median(y_diffs[rid]))
        else:
            tx = ty = 0

        # 计算目标区域坐标（边界保护）
        dst_x1 = max(0, x + tx)
        dst_y1 = max(0, y + ty)
        dst_x2 = min(width, x + tx + w)
        dst_y2 = min(height, y + ty + h)

        if dst_x1 >= dst_x2 or dst_y1 >= dst_y2:
            continue

        # 反推回源区域
        src_x1 = dst_x1 - (x + tx)
        src_y1 = dst_y1 - (y + ty)
        src_x2 = src_x1 + (dst_x2 - dst_x1)
        src_y2 = src_y1 + (dst_y2 - dst_y1)

        roi_slice = roi_patch[src_y1:src_y2, src_x1:src_x2]
        if roi_slice.size == 0:
            continue

        new_mask_bool[dst_y1:dst_y2, dst_x1:dst_x2] |= roi_slice

    return np.where(new_mask_bool, 255, 0).astype(last_mask.dtype)


# 将 QP 映射到 JPEG 质量因子（1-100）
def get_jpegquality_from_qp(qp):
    qstep = 2 ** ((qp - 4) / 6)
    scale = 6.25 * qstep
    quality = 5000 / scale if scale >= 100 else (200 - scale) / 2
    return quality


# 线性压缩：先缩小再放大，用 scale 表示压缩强度（0-1）
def _resize_compress(frame, scale):
    scale = float(scale)
    scale = max(0.1, min(1.0, scale))
    h, w = frame.shape[:2]
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# 用 JPEG 编码后的字节数衡量体积
def jpeg_encoded_size(frame, quality=85):
    quality = max(5, min(100, int(quality)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return 0
    return int(len(buf))


# 模拟不同区域使用不同压缩策略的效果
# method:
# - "jpeg": 用 QP 映射 JPEG 质量
# - "resize": 用 scale 表示压缩强度（线性指标）
def simulate_encoding(original_frame, mask, roi_qp, non_roi_qp, method="jpeg", roi_scale=1.0, non_roi_scale=0.5):
    if method == "resize":
        roi_decoded = _resize_compress(original_frame, roi_scale)
        non_roi_decoded = _resize_compress(original_frame, non_roi_scale)
    else:
        roi_quality = max(5, min(100, int(get_jpegquality_from_qp(roi_qp))))
        non_roi_quality = max(5, min(100, int(get_jpegquality_from_qp(non_roi_qp))))

        # ROI 高质量编码
        roi_frame = original_frame.copy()
        _, roi_encoded = cv2.imencode(".jpg", roi_frame, [cv2.IMWRITE_JPEG_QUALITY, roi_quality])
        roi_decoded = cv2.imdecode(roi_encoded, cv2.IMREAD_COLOR)

        # 非 ROI 低质量编码
        non_roi_frame = original_frame.copy()
        _, non_roi_encoded = cv2.imencode(".jpg", non_roi_frame, [cv2.IMWRITE_JPEG_QUALITY, non_roi_quality])
        non_roi_decoded = cv2.imdecode(non_roi_encoded, cv2.IMREAD_COLOR)

    # 合并两种质量区域
    mask_3ch = cv2.merge([mask, mask, mask])
    result = np.where(mask_3ch > 0, roi_decoded, non_roi_decoded)

    # 添加文本说明
    if method == "resize":
        cv2.putText(result, f"ROI scale: {roi_scale}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(result, f"非 ROI scale: {non_roi_scale}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    else:
        cv2.putText(result, f"ROI QP: {roi_qp}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(result, f"非 ROI QP: {non_roi_qp}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    return result.astype(np.uint8)
