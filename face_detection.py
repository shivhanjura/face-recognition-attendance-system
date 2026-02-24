import cv2
from mtcnn import MTCNN

'''
MTCNN Returns
[
  {
    'box': [x, y, width, height],
    'confidence': 0.99,
    'keypoints': {...}
  }
]
we are only concerned with mtcnn

It only tells you a face is there', nothing else
'''

detector = MTCNN() #create object

cap = cv2.VideoCapture(0)

if not cap.isOpened():
  print("Error. Could not open webcam.")
  exit()

while True:
  ret, frame = cap.read()

  if not ret:
    print("Failed to grab frame")
    break
    

  rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #Converted frame from RGB to BGR

  faces = detector.detect_faces(rgb_frame) #returns a list of dictionaries, each dictionary for a face

  for face in faces:
    x, y, width, height = face['box']
    # .rectangle makes a rectangle
    cv2.rectangle(frame, (x,y), (x+width, y+height),(0, 255, 0),2) #frame we are drawing on, top left corner, bottom right corner, color, thickness (-1 makes it filled)

  cv2.imshow("Face Detection", frame)

  if cv2.waitKey(1) & 0xFF == ord('q'):
    break
cap.release()
cv2.destroyAllWindows()  