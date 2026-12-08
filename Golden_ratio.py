import cv2
import dlib
import numpy as np
from imutils import face_utils

# Load pre-trained shape predictor (68 landmarks)
predictor_path = "shape_predictor_68_face_landmarks.dat"
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)

# Golden Ratio constant
GOLDEN_RATIO = 1.618

def euclidean_dist(ptA, ptB):
    return np.linalg.norm(np.array(ptA) - np.array(ptB))

def calculate_ratios(landmarks):
    # Convert to numpy for indexing
    pts = np.array(landmarks)

    ratios = []

    # Example facial golden ratios (you can expand with more):
    # 1. Length of face / width of face
    face_length = euclidean_dist(pts[8], pts[27])  # Chin to nose bridge
    face_width = euclidean_dist(pts[0], pts[16])   # Left cheek to right cheek
    ratios.append(face_length / face_width)

    # 2. Distance between eyes / width of nose
    eye_distance = euclidean_dist(pts[36], pts[45])
    nose_width = euclidean_dist(pts[31], pts[35])
    ratios.append(eye_distance / nose_width)

    # 3. Lips width / nose width
    lips_width = euclidean_dist(pts[48], pts[54])
    ratios.append(lips_width / nose_width)

    # 4. Nose tip to chin / nose bridge to nose tip
    upper_nose = euclidean_dist(pts[27], pts[33])
    lower_face = euclidean_dist(pts[33], pts[8])
    ratios.append(lower_face / upper_nose)

    return ratios

def golden_ratio_score(ratios):
    diffs = [abs(r - GOLDEN_RATIO) for r in ratios]
    score = 100 - (np.mean(diffs) / GOLDEN_RATIO) * 100  # Higher is better
    return max(0, min(100, round(score, 2)))

def process_image(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    faces = detector(gray, 1)

    if len(faces) == 0:
        print("No face detected.")
        return

    for (i, face) in enumerate(faces):
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        # Draw landmarks
        for (x, y) in shape:
            cv2.circle(img, (x, y), 2, (0, 255, 0), -1)

        ratios = calculate_ratios(shape)
        score = golden_ratio_score(ratios)

        print(f"Golden Ratio Score: {score}/100")

        cv2.putText(img, f"Golden Ratio Score: {score}/100", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.imshow("Golden Ratio Analysis", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# Example usage
process_image("face.jpg")  # Replace with your own image
