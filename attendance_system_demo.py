import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine

'''
Steps:
Create objects to detect face and create embeddings from modules
Create dictionary for faces and set for Attendance
Create object cap to access camera
Set keys for quit and store.
Begin loop.
Frame reads frames.
Convert frame from RGB to BGR.
Enter inside dictionary of faces detected.
Extract width, height, x, y and ensure it is inside frame
Resize face region to 160x160 for faceNet
Expand dimensions for Deep Learning
Convert to 1D Array
Initialize name as unknown and minDistance as infinity
Traverse through known faces and find the one with the closest embedding to the current face.
Put the name under the rectangle.
Show the frame in a window.
Register Key. If S, register new face. If Q, quit.
Print Attendance List.

'''
#Create objects to detect face and create embeddings from modules


detector = MTCNN()
embedder = FaceNet()

# Dictionary to store known faces
known_faces = {}

# Attendance set (to avoid duplicate marking). Set is a data structure that only stores unique values.
attendance = set()


#Create object cap to access camera
cap = cv2.VideoCapture(0)

print("Press 's' to register a face.")
print("Press 'q' to quit.")


#Begin loop.
while True:
    #Frame reads frames.
    ret, frame = cap.read()
    if not ret:
        break

    #Convert frame from RGB to BGR.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 
    faces = detector.detect_faces(rgb_frame)


    #Enter inside dictionary of faces detected.
    for face in faces:
        #Extract width, height, x, y and ensure it is inside frame
        x, y, w, h = face['box']
        x = max(0, x)
        y = max(0, y)
        x2 = min(frame.shape[1], x + w)
        y2 = min(frame.shape[0], y + h)

        face_region = rgb_frame[y:y2, x:x2]
        if face_region.size == 0:
            continue
        

        #Resize face region to 160x160 for faceNet
        face_resized = cv2.resize(face_region, (160, 160))
        #Expand dimensions for Deep Learning
        face_array = np.expand_dims(face_resized, axis=0)
        #Convert to 1D Array
        embedding = embedder.embeddings(face_array)[0]


        #Initialize name as unknown and minDistance as infinity
        name = "Unknown"
        min_distance = float("inf")

        # Compare with known faces i.e.
        #Traverse through known faces and find the one with the closest embedding to the current face.
        '''
        known_faces looks like
        {
         "Shiv":  [0.12, -0.44, 1.23, ..., 0.87],
         "Rahul": [0.33,  0.91, -0.55, ..., 1.02]
         }
        
        '''
        for known_name, known_embedding in known_faces.items():
            
            distance = cosine(known_embedding, embedding)

            if distance < min_distance:
                min_distance = distance
                name = known_name

        # Recognition threshold
        if min_distance > 0.4:
            name = "Unknown"
        else:
            attendance.add(name)

        #Put the name under the rectangle.
        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, name, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)
    
    #Show the frame in a window.
    cv2.imshow("Attendance System", frame)

    key = cv2.waitKey(1) & 0xFF

    # Press 's' to register face
    if key == ord('s'):
        if len(faces) == 1:
            person_name = input("Enter name: ")
            known_faces[person_name] = embedding
            print(f"{person_name} registered.")
        else:
            print("Make sure exactly one face is visible to register.")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\nAttendance List:")
for name in attendance:
    print(name)