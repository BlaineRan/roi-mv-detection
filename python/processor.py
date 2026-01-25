import time
import sys
import warnings
import numpy as np
import torch
import cv2
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor
from python.utils import (
    jpeg_encoded_size,
    fill_mask_from_boxes,
    get_motion_vector,
    get_mask_from_motion,
    simulate_encoding,
)


class Roi:
    def __init__(self, x1, y1, x2, y2, lable, score):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.lable = lable
        self.score = score


class Processor:
    def __init__(self):
        # 选择设备
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 推理模型类型，可选："fasterrcnn" / "yolov5"
        # 修改该变量即可切换模型
        self.model_type = "yolov5"

        # 加载模型
        self.model = self._load_model().to(self.device).eval()

        # ROI 相关缓存
        self.last_mask = None
        self.last_rois = []

        # 压缩策略，可选："jpeg" / "resize"
        self.compress_method = "resize"
        # 线性压缩强度（仅 resize 生效，0-1）
        self.roi_scale = 1.0
        self.non_roi_scale = 0.2
        # QP 设置（仅 jpeg 生效）
        self.roi_qp = 25
        self.non_roi_qp = 45
        # 日志统计用 JPEG 质量
        self.log_jpeg_quality = 85

        # 首帧标记
        self.is_first = True

        # 当前帧尺寸
        self.height = 1080
        self.width = 1920

    # ------------------------- 公共工具方法 -------------------------
    # 根据 model_type 加载模型
    def _load_model(self):
        if self.model_type == "yolov5":
            try:
                repo = "ultralytics/yolov5:v7.0"
                # 屏蔽 YOLOv5 内部 AMP 的弃用警告（不影响功能）
                warnings.filterwarnings(
                    "ignore",
                    category=FutureWarning,
                    message=r".*torch\.cuda\.amp\.autocast.*deprecated.*",
                )
                # 是否允许 torch.load 使用 weights_only=False（信任权重时可开启）
                allow_unsafe_load = True
                # 先确保仓库存在，并把模型类加入安全白名单，适配 PyTorch 2.6 的 weights_only 默认值变化
                YoloV5Model = None
                allow = []
                try:
                    repo_dir = torch.hub._get_cache_or_reload(repo, force_reload=False, trust_repo=True)
                    if repo_dir not in sys.path:
                        sys.path.append(repo_dir)
                    from models.yolo import Model as YoloV5Model
                    try:
                        from models.yolo import Detect as YoloV5Detect
                        allow.append(YoloV5Detect)
                    except Exception:
                        pass
                    try:
                        from models.common import AutoShape as YoloV5AutoShape
                        allow.append(YoloV5AutoShape)
                    except Exception:
                        pass
                    allow.append(YoloV5Model)
                    if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
                        torch.serialization.add_safe_globals(allow)
                except Exception:
                    # 兜底：即使白名单失败，也继续尝试加载，方便拿到真实报错
                    pass

                def _load_with_optional_weights_only_override():
                    if not allow_unsafe_load:
                        return torch.hub.load(repo, "yolov5n", pretrained=True, trust_repo=True, force_reload=True)
                    # 仅在本地信任权重时使用该路径
                    orig_load = torch.load

                    def _patched_load(*args, **kwargs):
                        kwargs.setdefault("weights_only", False)
                        return orig_load(*args, **kwargs)

                    torch.load = _patched_load
                    try:
                        return torch.hub.load(repo, "yolov5n", pretrained=True, trust_repo=True, force_reload=True)
                    finally:
                        torch.load = orig_load

                if hasattr(torch, "serialization") and hasattr(torch.serialization, "safe_globals") and YoloV5Model is not None:
                    with torch.serialization.safe_globals([YoloV5Model]):
                        return _load_with_optional_weights_only_override()

                return _load_with_optional_weights_only_override()
            except Exception as exc:
                raise RuntimeError(f"加载 YOLOv5 失败，请确认已安装依赖并可访问模型资源。原始错误: {exc}") from exc
        return fasterrcnn_resnet50_fpn(weights="DEFAULT")

    # 对 BGR 图像进行一次目标检测推理，返回 boxes/labels/scores 的 numpy 结果
    def _infer(self, frame_bgr):
        if self.model_type == "yolov5":
            with torch.no_grad():
                results = self.model(frame_bgr)
            pred = results.xyxy[0]
            if pred is None or pred.shape[0] == 0:
                return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))
            boxes = pred[:, :4].cpu().numpy()
            scores = pred[:, 4].cpu().numpy()
            labels = pred[:, 5].cpu().numpy().astype(int)
            return boxes, labels, scores

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = to_tensor(frame_rgb).to(self.device)
        with torch.no_grad():
            result = self.model([tensor])[0]

        boxes = result["boxes"].cpu().numpy()
        labels = result["labels"].cpu().numpy()
        scores = result["scores"].cpu().numpy()
        return boxes, labels, scores

    # 在图像上绘制检测框，返回绘制的目标数量
    def _draw_boxes(self, frame, boxes, scores, labels=None, score_thr=0.5, draw_label=False):
        count = 0
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            sc = scores[i]
            if sc < score_thr:
                continue

            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)

            if draw_label and labels is not None:
                lab = labels[i]
                cv2.putText(
                    frame,
                    f"id:{lab} {sc:.2f}",
                    (p1[0], max(p1[1] - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
            count += 1
        return count

    # ------------------------- CV 流程 -------------------------
    # OpenCV 读帧场景：frame 为 numpy.ndarray(BGR)，返回 processed_frame, origin_frame, accuracy
    def process_frame_cv(self, frame):
        t0 = time.perf_counter()
        # 获取图像尺寸
        height, width, _ = frame.shape
        self.height = height
        self.width = width

        # 当前帧的 ROI mask
        cur_mask = np.zeros((self.height, self.width), dtype=np.uint8)

        # 推理输入帧（可能经过模拟编码）
        infer_frame = frame.copy()
        origin_frame = frame.copy()
        t_prep = time.perf_counter()

        # 首帧不做压缩
        if self.is_first:
            self.is_first = False
        else:
            # 使用上一帧的 mask 对非 ROI 区域做更高压缩
            infer_frame = simulate_encoding(
                frame.copy(),
                self.last_mask,
                self.roi_qp,
                self.non_roi_qp,
                method=self.compress_method,
                roi_scale=self.roi_scale,
                non_roi_scale=self.non_roi_scale,
            )
        t_compress = time.perf_counter()

        # 推理（压缩帧）
        boxes, labels, scores = self._infer(infer_frame)
        t_infer_low = time.perf_counter()

        # 推理（原始帧，用于精度对比）
        origin_boxes, origin_labels, origin_scores = self._infer(origin_frame)
        t_infer_high = time.perf_counter()

        # 在 origin_frame 上绘制“高质量”检测框
        self._draw_boxes(origin_frame, origin_boxes, origin_scores, origin_labels, draw_label=False)

        # 在 infer_frame 上绘制检测框 + 更新 mask
        count = self._draw_boxes(infer_frame, boxes, scores, labels, draw_label=True)
        fill_mask_from_boxes(cur_mask, boxes, scores)
        t_draw = time.perf_counter()

        # 记录当前 mask，供下一帧使用
        self.last_mask = cur_mask

        # 计算精度：低质检测结果 / 高质检测结果
        keep = (origin_scores > 0.5).sum().item() if hasattr(origin_scores, "sum") else int((origin_scores > 0.5).sum())
        accuracy = 1.0
        if keep != 0:
            accuracy = count / keep

        raw_kb = origin_frame.nbytes / 1024.0
        comp_kb = jpeg_encoded_size(infer_frame, self.log_jpeg_quality) / 1024.0
        print(f"识别到了{count}个结果，精度为: {accuracy} | 原始: {raw_kb:.1f}KB, 压缩: {comp_kb:.1f}KB")
        t_end = time.perf_counter()
        print(
            "时间统计(ms): "
            f"prep={(t_prep - t0) * 1000:.2f}, "
            f"compress={(t_compress - t_prep) * 1000:.2f}, "
            f"infer_low={(t_infer_low - t_compress) * 1000:.2f}, "
            f"infer_high={(t_infer_high - t_infer_low) * 1000:.2f}, "
            f"draw={(t_draw - t_infer_high) * 1000:.2f}, "
            f"post={(t_end - t_draw) * 1000:.2f}"
        )
        return infer_frame, origin_frame, accuracy

    # ------------------------- `AV` 流程 -------------------------
    # PyAV 读帧场景：frame 为 av.VideoFrame，返回 processed_frame, origin_frame, accuracy
    def process_frame_av(self, frame):
        t0 = time.perf_counter()
        was_first = self.is_first

        # 获取图像尺寸
        height = frame.height
        width = frame.width
        self.height = height
        self.width = width

        # 当前帧的 ROI mask
        cur_mask = np.zeros((self.height, self.width), dtype=np.uint8)

        # 获取 MV 数据
        mv_data = get_motion_vector(frame)
        t_mv = time.perf_counter()

        # 转成 BGR ndarray
        infer_frame = frame.to_ndarray(format="bgr24")
        origin_frame = infer_frame.copy()
        t_decode = time.perf_counter()

        # 首帧不做压缩
        t_mask = t_decode
        new_mask = None
        if self.is_first:
            self.is_first = False
        else:
            # 根据 MV 估算 ROI
            new_mask = get_mask_from_motion(
                self.last_mask,
                self.last_rois,
                mv_data,
                min_overlap_ratio=0.3,
            )
            t_mask = time.perf_counter()

            # 模拟编码（ROI 高质量，非 ROI 低质量）
            infer_frame = simulate_encoding(
                infer_frame,
                new_mask,
                self.roi_qp,
                self.non_roi_qp,
                method=self.compress_method,
                roi_scale=self.roi_scale,
                non_roi_scale=self.non_roi_scale,
            )
        t_compress = time.perf_counter()

        # 清空上一帧 ROI 列表
        self.last_rois = []

        # 推理（压缩帧）
        boxes, labels, scores = self._infer(infer_frame)
        t_infer_low = time.perf_counter()

        # 推理（原始帧，用于精度对比）
        origin_boxes, origin_labels, origin_scores = self._infer(origin_frame)
        t_infer_high = time.perf_counter()

        # 绘制原始帧检测框
        self._draw_boxes(origin_frame, origin_boxes, origin_scores, origin_labels, draw_label=False)

        # 绘制压缩帧检测框 + 更新 mask
        count = self._draw_boxes(infer_frame, boxes, scores, labels, draw_label=False)
        fill_mask_from_boxes(cur_mask, boxes, scores)
        t_draw = time.perf_counter()

        # 记录 ROI 列表
        for (x1, y1, x2, y2), lab, sc in zip(boxes, labels, scores):
            if sc < 0.5:
                continue
            self.last_rois.append(Roi(x1, y1, x2, y2, lab, sc))

        # 记录当前 mask
        self.last_mask = cur_mask

        # 计算精度
        keep = (origin_scores > 0.5).sum().item() if hasattr(origin_scores, "sum") else int((origin_scores > 0.5).sum())
        accuracy = 1.0
        if keep != 0:
            accuracy = count / keep

        raw_kb = origin_frame.nbytes / 1024.0
        comp_kb = jpeg_encoded_size(infer_frame, self.log_jpeg_quality) / 1024.0
        print(f"识别到了{count}个结果，精度为: {accuracy:.4f} | 原始: {raw_kb:.1f}KB, 压缩: {comp_kb:.1f}KB")
        t_end = time.perf_counter()
        print(
            "时间统计(ms): "
            f"mv={(t_mv - t0) * 1000:.2f}, "
            f"decode={(t_decode - t_mv) * 1000:.2f}, "
            f"mask={(t_mask - t_decode) * 1000:.2f}, "
            f"compress={(t_compress - t_mask) * 1000:.2f}, "
            f"infer_low={(t_infer_low - t_compress) * 1000:.2f}, "
            f"infer_high={(t_infer_high - t_infer_low) * 1000:.2f}, "
            f"draw={(t_draw - t_infer_high) * 1000:.2f}, "
            f"post={(t_end - t_draw) * 1000:.2f}"
        )
        return infer_frame, origin_frame, accuracy


