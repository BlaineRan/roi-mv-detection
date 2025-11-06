def get_mask_from_motion(self,mv_data,min_overlap_ratio = 0.3):

    if self.last_mask is None or mv_data is None:
        return self.last_mask
    
    height, width = self.last_mask.shape
    new_mask = np.zeros_like(self.last_mask)
    
    
    # connectivity=4表示认为四个方向为相邻(即不包含对角)
    # labels就是将mask中的255转换为编号的结果，0是背景
    num_labels, labels = cv2.connectedComponents((self.last_mask > 0).astype(np.uint8), connectivity=4)
    # 因为背景也算一个类别，所以小于等于1就是没有roi了
    if num_labels <= 1:
        return np.zeros_like(self.last_mask)
    
    # 预分桶，记录每个roi的mv
    # 0是背景，所以要+1
    x_diffs = [[] for _ in range(len(self.last_rois)+1)]
    y_diffs = [[] for _ in range(len(self.last_rois)+1)]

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
        
        # 找到与哪个 ROI 重叠最多
        # 得到的counts中，键是编号，值是像素数量
        counts = np.bincount(patch.ravel(), minlength=num_labels)
        # 忽略背景
        counts[0] = 0  
        # 取像素最多的编号
        rid = int(counts.argmax())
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

    # 2) 按 ROI 整体平移
    new_mask = np.zeros_like(self.last_mask)
    for rid in range(1, num_labels):
        # roi_mask取labels中对应编号的区域作为掩码区域
        roi_mask = (labels == rid).astype(np.uint8) * 255
        dx_list, dy_list = x_diffs[rid], y_diffs[rid]

        if len(dx_list) > 0:
            tx, ty = float(np.median(dx_list)), float(np.median(dy_list))
            # 仿射矩阵，平移
            M = np.array([[1, 0, tx],
                        [0, 1, ty]], dtype=np.float32)
            
            warped_roi = cv2.warpAffine(roi_mask, M, (width, height),
                                        flags=cv2.INTER_NEAREST, borderValue=0)
            
            # 最大值合成，可以看作不会超过最大值的矩阵加法
            new_mask = np.maximum(new_mask, warped_roi)
        else:
            new_mask = np.maximum(new_mask, roi_mask)
                        
    return new_mask
