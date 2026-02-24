import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine


# Initialize detector and embedder
detector = MTCNN()
embedder = FaceNet()

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()
known_embedding = None
while True:
    ret, frame = cap.read()

    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    #We keep the following in Try as MTCNN crashes when it detects no faces and end the loop.
    try:
        faces = detector.detect_faces(rgb_frame)
    except Exception as e:
        print("Detection error:", e)
        faces = []
    #known_embedding = None
    
    for face in faces:
        x, y, width, height = face['box']

        #an image in OpenCV is a NumPy array with shape = frame.shape() which returns (height, width, channels)


        # Fix negative values
        x = max(0, x) #ensures that left edge stays above zero
        y = max(0, y) #ensures right edge stays above zero
        x2 = min(frame.shape[1], x + width) #frame.shape[1] is width of frame
        y2 = min(frame.shape[0], y + height) #frame.shape[0] is height of frame

        face_region = rgb_frame[y:y2, x:x2] #cropping

        if face_region.size == 0:
            continue

        # Resize face to 160x160 (FaceNet requirement)
        face_resized = cv2.resize(face_region, (160, 160))
        #FaceNet trains its model on images of size 160x160 so we need to transform face_region to this size

        # Convert to numpy array and expand dimensions
        face_array = np.asarray(face_resized)
        face_array = np.expand_dims(face_array, axis=0)

        #DEEP LEARNING models expect (batch_size, height, width, channels)
        #We have (160, 160, 3) and it is converted (1, 160, 160, 3) as there is one face

        # Generate embedding
        embedding = embedder.embeddings(face_array)[0] #converts array into face vector -> (1, 512) for example
        #we extract only the first row (512,) so now its a 1D Vector


        if known_embedding is None:
            known_embedding = embedding
            print("Stored first face as known face")
        else:
            distance = cosine(known_embedding, embedding) #cosine is always used to find difference in vectors of two faces
            print("Distance:", distance) #returns from 0 to 1

            if distance < 0.4: 
                print("Same person")
            else:
                print("Different person")


        print("Embedding shape:", embedding.shape)


        # Draw box
        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Face Embedding Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
