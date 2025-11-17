import os
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None

class YoloONNX:
    """Minimal YOLOv8-ish ONNX wrapper (CPU)."""
    def __init__(self, path:str, providers=None):
        if ort is None:
            raise RuntimeError("onnxruntime not installed")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        self.session = ort.InferenceSession(path, providers=providers or ["CPUExecutionProvider"])
        self.inp_name = self.session.get_inputs()[0].name
        self.out_names = [o.name for o in self.session.get_outputs()]

    def preprocess(self, img, size=640):
        import cv2
        h, w = img.shape[:2]
        r = size / max(h, w)
        nh, nw = int(h*r), int(w*r)
        resized = cv2.resize(img, (nw, nh))
        top = (size - nh) // 2
        left = (size - nw) // 2
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[top:top+nh, left:left+nw] = resized
        x = canvas[:, :, ::-1].transpose(2,0,1)  # BGR->RGB, HWC->CHW
        x = x.astype(np.float32) / 255.0
        return x[None], r, (left, top), (h, w)

    def _nms(self, boxes, scores, iou_thres=0.5):
        # simple NMS using OpenCV if available; else a pythonic fallback
        try:
            import cv2
            idxs = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), score_threshold=0.0, nms_threshold=iou_thres)
            if len(idxs)==0: return []
            return np.array(idxs).reshape(-1).tolist()
        except Exception:
            # fallback
            keep = []
            boxes = np.array(boxes, dtype=np.float32)
            scores = np.array(scores, dtype=np.float32)
            idxs = scores.argsort()[::-1]
            while idxs.size > 0:
                i = idxs[0]
                keep.append(i)
                if idxs.size == 1: break
                rest = idxs[1:]
                xx1 = np.maximum(boxes[i,0], boxes[rest,0])
                yy1 = np.maximum(boxes[i,1], boxes[rest,1])
                xx2 = np.minimum(boxes[i,2], boxes[rest,2])
                yy2 = np.minimum(boxes[i,3], boxes[rest,3])
                w = np.maximum(0.0, xx2 - xx1)
                h = np.maximum(0.0, yy2 - yy1)
                inter = w*h
                area_i = (boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1])
                area_r = (boxes[rest,2]-boxes[rest,0])*(boxes[rest,3]-boxes[rest,1])
                iou = inter / (area_i + area_r - inter + 1e-6)
                idxs = rest[iou <= iou_thres]
            return keep

    def infer(self, img, conf_thres=0.35, iou_thres=0.5):
        x, r, pad, orig_hw = self.preprocess(img)
        out = self.session.run(self.out_names, {self.inp_name: x})
        pred = out[0]
        if pred.ndim == 3 and pred.shape[1] == 84:
            pred = np.transpose(pred, (0,2,1))  # (1,N,84)
        pred = pred[0]  # (N,84)

        boxes_cxcywh = pred[:, :4]
        scores_all = pred[:, 4:]
        cls_ids = np.argmax(scores_all, axis=1)
        confs = scores_all[np.arange(scores_all.shape[0]), cls_ids]

        keep = confs > conf_thres
        if not np.any(keep):
            return []

        boxes = boxes_cxcywh[keep]
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        # convert to xyxy (in the 640 padded space)
        xyxy = np.zeros_like(boxes)
        xyxy[:,0] = (boxes[:,0] - boxes[:,2]/2)  # x1
        xyxy[:,1] = (boxes[:,1] - boxes[:,3]/2)  # y1
        xyxy[:,2] = (boxes[:,0] + boxes[:,2]/2)  # x2
        xyxy[:,3] = (boxes[:,1] + boxes[:,3]/2)  # y2

        left, top = pad
        oh, ow = orig_hw
        scale = 640 / max(oh, ow)

        # remove padding & scale back
        xyxy[:,[0,2]] = (xyxy[:,[0,2]] - left) / scale
        xyxy[:,[1,3]] = (xyxy[:,[1,3]] - top)  / scale
        xyxy[:,0::2] = np.clip(xyxy[:,0::2], 0, ow-1)
        xyxy[:,1::2] = np.clip(xyxy[:,1::2], 0, oh-1)

        keep_idx = self._nms(xyxy, confs, iou_thres=iou_thres)
        return [(xyxy[i], int(cls_ids[i]), float(confs[i])) for i in keep_idx]
