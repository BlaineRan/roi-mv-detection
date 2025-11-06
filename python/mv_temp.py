
def _invalidate_mask_cache(self):
    """重置基于 last_mask 的缓存，确保掩码更新后不会读到旧数据。"""
    self._mask_cache_ref = None
    self._mask_component_labels = None
    self._mask_component_count = 0
    self._mask_block_cache = {}

def _set_last_mask(self, mask):
    """统一更新 last_mask，并自动使相关缓存失效。"""
    self.last_mask = mask
    self._invalidate_mask_cache()

def _ensure_mask_components(self):
    """
    懒加载连通域结果，避免重复调用 connectedComponents。
    只有在缓存对应的掩码对象发生变化时才会重新计算。
    """
    if self._mask_cache_ref is self.last_mask and self._mask_component_labels is not None:
        return

    mask_binary = (self.last_mask > 0).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(mask_binary, connectivity=4)
    self._mask_component_labels = labels
    self._mask_component_count = num_labels
    self._mask_block_cache = {}
    self._mask_cache_ref = self.last_mask

def _get_block_lookup(self, block_w, block_h, width, height):
    """
    构建/复用宏块级别的 ROI 映射。
    以 (block_w, block_h) 作为 key 缓存，避免对每个 mv 都切片+统计。
    """
    key = (int(block_w), int(block_h))
    cached = self._mask_block_cache.get(key)
    if cached is not None:
        return cached

    labels = self._mask_component_labels
    num_labels = self._mask_component_count
    rows = math.ceil(height / float(block_h))
    cols = math.ceil(width / float(block_w))
    block_ids = np.zeros((rows, cols), dtype=np.int32)
    block_overlap = np.zeros((rows, cols), dtype=np.float32)

    for by in range(rows):
        sy1 = by * block_h
        sy2 = min(sy1 + block_h, height)
        for bx in range(cols):
            sx1 = bx * block_w
            sx2 = min(sx1 + block_w, width)

            patch = labels[sy1:sy2, sx1:sx2]
            if patch.size == 0:
                continue

            counts = np.bincount(patch.ravel(), minlength=num_labels)
            counts[0] = 0
            rid = int(counts.argmax())
            pix_in_roi = counts[rid] if rid != 0 else 0

            block_ids[by, bx] = rid
            block_overlap[by, bx] = (pix_in_roi / float(patch.size)) if pix_in_roi > 0 else 0.0

    self._mask_block_cache[key] = (block_ids, block_overlap)
    return self._mask_block_cache[key]

def get_mask_from_motion2(self, mv_data, min_overlap_ratio=0.3):
    if self.last_mask is None or mv_data is None:
        return self.last_mask

    height, width = self.last_mask.shape
    self._ensure_mask_components()
    num_labels = self._mask_component_count
    labels = self._mask_component_labels

    # 若上一帧没有 ROI，直接返回全零掩码，省去后续计算。
    if num_labels <= 1:
        return np.zeros_like(self.last_mask)

    # 以连通域数量为基准创建桶，避免 ROI 数量波动造成的越界。
    bucket_len = max(len(self.last_rois) + 1, num_labels)
    x_diffs = [[] for _ in range(bucket_len)]
    y_diffs = [[] for _ in range(bucket_len)]

    for mv in mv_data:
        # 仅处理前向预测宏块，与原逻辑保持一致。
        if mv is None or getattr(mv, "source", None) != 1:
            continue

        block_w = max(1, int(getattr(mv, "w", 0) or 0))
        block_h = max(1, int(getattr(mv, "h", 0) or 0))
        src_x = int(getattr(mv, "src_x", 0) or 0)
        src_y = int(getattr(mv, "src_y", 0) or 0)

        sx1 = max(0, src_x)
        sy1 = max(0, src_y)
        if sx1 >= width or sy1 >= height:
            continue

        sx2 = min(width, sx1 + block_w)
        sy2 = min(height, sy1 + block_h)
        if sx2 <= sx1 or sy2 <= sy1:
            continue

        # block_ids 缓存了“宏块 -> ROI 众数”的结果，避免重复 np.bincount。
        block_ids, block_overlap = self._get_block_lookup(block_w, block_h, width, height)
        bx = min(block_ids.shape[1] - 1, sx1 // block_w)
        by = min(block_ids.shape[0] - 1, sy1 // block_h)

        rid = int(block_ids[by, bx])
        overlap = float(block_overlap[by, bx])

        # 缓存图粗略判定不过关时，再做一次精确重算守住准确度。
        if overlap < min_overlap_ratio:
            patch = labels[sy1:sy2, sx1:sx2]
            if patch.size == 0:
                continue
            counts = np.bincount(patch.ravel(), minlength=num_labels)
            counts[0] = 0
            rid = int(counts.argmax())
            pix_in_roi = counts[rid] if rid != 0 else 0
            overlap = (pix_in_roi / float(patch.size)) if pix_in_roi > 0 else 0.0

        if rid == 0 or overlap < min_overlap_ratio:
            continue

        # motion 以 1/8 像素为单位，保持原有换算。
        x_diffs[rid].append(float(getattr(mv, "motion_x", 0) or 0) / 8.0)
        y_diffs[rid].append(float(getattr(mv, "motion_y", 0) or 0) / 8.0)

    new_mask = np.zeros_like(self.last_mask)
    for rid in range(1, num_labels):
        roi_mask = (labels == rid).astype(np.uint8) * 255
        if not roi_mask.any():
            continue

        ys, xs = np.nonzero(roi_mask)
        y1, y2 = ys.min(), ys.max() + 1
        x1, x2 = xs.min(), xs.max() + 1
        roi_crop = roi_mask[y1:y2, x1:x2]
        dx_list, dy_list = x_diffs[rid], y_diffs[rid]

        if dx_list:
            # 中位数可以抵消离群值，再将结果四舍五入到像素级别。
            tx = float(np.median(dx_list))
            ty = float(np.median(dy_list))
            tx_int = int(round(tx))
            ty_int = int(round(ty))

            # 下面的裁剪逻辑确保 src/dst 的切片大小完全一致，避免 broadcast 报错。
            roi_h, roi_w = roi_crop.shape
            dst_y1 = y1 + ty_int
            dst_x1 = x1 + tx_int
            src_y1 = 0
            src_x1 = 0

            if dst_y1 < 0:
                src_y1 = -dst_y1
                dst_y1 = 0
            if dst_x1 < 0:
                src_x1 = -dst_x1
                dst_x1 = 0

            dst_y2 = dst_y1 + (roi_h - src_y1)
            dst_x2 = dst_x1 + (roi_w - src_x1)
            src_y2 = roi_h
            src_x2 = roi_w

            if dst_y2 > height:
                cut = dst_y2 - height
                dst_y2 = height
                src_y2 -= cut
            if dst_x2 > width:
                cut = dst_x2 - width
                dst_x2 = width
                src_x2 -= cut

            if dst_y1 < dst_y2 and dst_x1 < dst_x2 and src_y1 < src_y2 and src_x1 < src_x2:
                new_mask[dst_y1:dst_y2, dst_x1:dst_x2] = np.maximum(
                    new_mask[dst_y1:dst_y2, dst_x1:dst_x2],
                    roi_crop[src_y1:src_y2, src_x1:src_x2]
                )
        else:
            new_mask[y1:y2, x1:x2] = np.maximum(new_mask[y1:y2, x1:x2], roi_crop)

    return new_mask
