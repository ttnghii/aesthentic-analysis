import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

class AestheticAnalyzer:
    def __init__(self):
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6
        )

    def analyze_face(self, bgr_image):
        """
        Analyzes the face returning annotated image and aesthetic metrics based on ROIs.
        """
        results = self.face_mesh.process(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
        if not results.multi_face_landmarks:
            return None, {"error": "No face detected"}

        landmarks = results.multi_face_landmarks[0]
        h, w, _ = bgr_image.shape
        
        # Calculate Edge Density on Forehead Region as a proxy for wrinkles
        # Forehead landmark index: roughly 10 (top center), 109, 338
        forehead_pts = [10, 109, 67, 103, 54, 284, 297, 338]
        pts = np.array([[(int(landmarks.landmark[p].x * w), int(landmarks.landmark[p].y * h))] for p in forehead_pts])
        
        rect = cv2.boundingRect(pts)
        x_r, y_r, w_r, h_r = rect
        # Expand slightly upward for forehead
        y_r = max(0, y_r - int(h_r * 0.8))
        h_r = int(h_r * 1.5)
        
        wrinkle_score = 0
        roi_forehead = None
        if w_r > 0 and h_r > 0 and (y_r + h_r) <= h and (x_r + w_r) <= w:
            roi_forehead = bgr_image[y_r:y_r+h_r, x_r:x_r+w_r]
            gray_roi = cv2.cvtColor(roi_forehead, cv2.COLOR_BGR2GRAY)
            # Use Canny edge detection
            edges = cv2.Canny(gray_roi, 50, 150)
            wrinkle_score = np.sum(edges > 0) / (w_r * h_r)  # Edge density %
            
        # Analyze overall skin texture using variance of laplacian (blurriness/texture proxy)
        # Using a center crop roughly around the cheeks
        left_cheek = 205
        right_cheek = 425
        cx1, cy1 = int(landmarks.landmark[left_cheek].x * w), int(landmarks.landmark[left_cheek].y * h)
        cx2, cy2 = int(landmarks.landmark[right_cheek].x * w), int(landmarks.landmark[right_cheek].y * h)
        
        # Simple extraction of a cheek patch
        patch_size = int(w * 0.05)
        skin_texture_score = 0
        try:
            cheek_patch = bgr_image[cy1-patch_size:cy1+patch_size, cx1-patch_size:cx1+patch_size]
            gray_patch = cv2.cvtColor(cheek_patch, cv2.COLOR_BGR2GRAY)
            skin_texture_score = cv2.Laplacian(gray_patch, cv2.CV_64F).var() 
            # Higher variance could indicate more skin texture (pores, spots) or just focus
        except:
            pass

        # Annotate image
        annotated_img = bgr_image.copy()
        # Draw bounding boxes for visualization
        if w_r > 0 and h_r > 0:
            cv2.rectangle(annotated_img, (x_r, y_r), (x_r + w_r, y_r + h_r), (0, 255, 0), 2)
            cv2.putText(annotated_img, 'Forehead ROI', (x_r, y_r - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.rectangle(annotated_img, (cx1-patch_size, cy1-patch_size), (cx1+patch_size, cy1+patch_size), (255, 0, 0), 2)
        cv2.putText(annotated_img, 'Cheek ROI', (cx1-patch_size, cy1 - patch_size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        metrics = {
            "wrinkle_density": float(wrinkle_score),
            "skin_texture_variance": float(skin_texture_score)
        }
        
        return annotated_img, metrics


def compare_metrics(past_metrics, current_metrics):
    """
    Compares metrics between past and current to find percentage change
    """
    changes = {}
    for k in past_metrics.keys():
        if k in current_metrics:
            past_val = past_metrics[k]
            curr_val = current_metrics[k]
            if past_val == 0:
                perc_change = 0 if curr_val == 0 else 100.0  # arbitrary
            else:
                perc_change = ((curr_val - past_val) / past_val) * 100.0
            changes[k] = {"past": past_val, "current": curr_val, "change_percent": perc_change}
    return changes

def get_aesthetic_prescription(changes):
    """
    Heuristic rules based engine
    """
    prescriptions = []
    
    if "wrinkle_density" in changes:
        w_change = changes["wrinkle_density"]["change_percent"]
        if w_change > 15.0:
            prescriptions.append({
                "issue": "Gia tăng nếp nhăn vùng trán",
                "recommendation": "Sử dụng các sản phẩm chứa Retinol, Peptide hỗ trợ tăng sinh Collagen. Massage nâng cơ vùng trán hàng ngày.",
                "severity": "High"
            })
        elif w_change > 5.0:
            prescriptions.append({
                "issue": "Xuất hiện rãnh nhăn nông",
                "recommendation": "Bổ sung độ ẩm với Hyaluronic Acid và sử dụng kem chống nắng phổ rộng.",
                "severity": "Medium"
            })
            
    if "skin_texture_variance" in changes:
        t_change = changes["skin_texture_variance"]["change_percent"]
        if t_change > 20.0:
            prescriptions.append({
                "issue": "Kết cấu da không đồng đều (Lỗ chân lông to, sần sùi)",
                "recommendation": "Tẩy da chết hóa học AHA/BHA định kỳ 2 lần/tuần, sử dụng Niacinamide để kiểm soát dầu và cải thiện lỗ chân lông.",
                "severity": "High"
            })
            
    if not prescriptions:
        prescriptions.append({
            "issue": "Da duy trì trạng thái tốt",
            "recommendation": "Tiếp tục chu trình dưỡng da hiện tại. Nhớ dặm lại kem chống nắng mỗi 2-3 tiếng.",
            "severity": "Low"
        })
        
    return prescriptions
