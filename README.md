# Real-Time-Face-Mask-Detector-Full-Project-Python-
Project overview

Goal: Detect whether a person in a camera feed is wearing a face mask (MASK vs NO MASK) in real-time.

Approach:

Use a CNN classifier (MobileNetV2 as a feature extractor + a small head) trained on labeled face images (mask / no_mask).

Use OpenCV DNN face detector to find faces in each video frame.

For each detected face, run the classifier to predict mask/no-mask and draw a bounding box + label.
What you get in this project:

train_mask_detector.py — training script that builds and trains a Keras model and saves it to mask_detector.model.

detect_mask_video.py — real-time inference script that runs on webcam (or a video file) using OpenCV.

requirements.txt — Python packages required.

Instructions to download the face detection model files used by OpenCV DNN.

Notes and troubleshooting Requirements
tips.
Folder structure (recommended)
face-mask-detector/
├── train_mask_detector.py
├── detect_mask_video.py
├── requirements.txt
├── dataset/ # your training dataset (see dataset section)
│ ├── with_mask/
│ └── without_mask/
├── face_detector/ # contains pretrained OpenCV DNN face detector files (download)
│ ├── deploy.prototxt
│ └── res10_300x300_ssd_iter_140000.caffemodel
└── output/
└── mask_detector.model
Requirements

Save this as requirements.txt:
opencv-python
tensorflow>=2.6
keras
imutils
numpy
pillow
scikit-learn
matplotlib

Install with:
pip install -r requirements.txt

Dataset

Use a labeled dataset with two folders: with_mask and without_mask. Example sources:

Public Kaggle datasets (search "face mask dataset")

Create your own by collecting images and labeling

Expect images of varying sizes; the training script will resize them to 224x224 for MobileNetV2.

Training script — train_mask_detector.py
# train_mask_detector.py
# compile
print('[INFO] compiling model...')
opt = Adam(learning_rate=INIT_LR)
model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])


# callbacks
os.makedirs(os.path.dirname(MODEL_OUTPUT), exist_ok=True)
checkpoint = ModelCheckpoint(MODEL_OUTPUT, monitor='val_loss', save_best_only=True, verbose=1)
early = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)


# train
print('[INFO] training head...')
history = model.fit(
aug.flow(trainX, trainY, batch_size=BS),
steps_per_epoch=len(trainX) // BS,
validation_data=(testX, testY),
validation_steps=len(testX) // BS,
epochs=EPOCHS,
callbacks=[checkpoint, early]
)


# unfreeze some layers and fine-tune
print('[INFO] fine-tuning model...')
for layer in baseModel.layers[-20:]: # unfreeze last 20 layers
layer.trainable = True


opt = Adam(learning_rate=INIT_LR / 10)
model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])


fine_history = model.fit(
aug.flow(trainX, trainY, batch_size=BS),
steps_per_epoch=len(trainX) // BS,
validation_data=(testX, testY),
validation_steps=len(testX) // BS,
epochs=EPOCHS // 2,
callbacks=[checkpoint, early]
)


print('[INFO] saving model to', MODEL_OUTPUT)
model.save(MODEL_OUTPUT, include_optimizer=False)
print('[INFO] training complete')


# optionally, save label binarizer mapping
import pickle
with open('output/labelbin.pickle', 'wb') as f:
pickle.dump(lb, f)


print('[INFO] saved label binarizer to output/labelbin.pickle')

# train_mask_detector.py
# compile
print('[INFO] compiling model...')
opt = Adam(learning_rate=INIT_LR)
model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])


# callbacks
os.makedirs(os.path.dirname(MODEL_OUTPUT), exist_ok=True)
checkpoint = ModelCheckpoint(MODEL_OUTPUT, monitor='val_loss', save_best_only=True, verbose=1)
early = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)


# train
print('[INFO] training head...')
history = model.fit(
aug.flow(trainX, trainY, batch_size=BS),
steps_per_epoch=len(trainX) // BS,
validation_data=(testX, testY),
validation_steps=len(testX) // BS,
epochs=EPOCHS,
callbacks=[checkpoint, early]
)


# unfreeze some layers and fine-tune
print('[INFO] fine-tuning model...')
for layer in baseModel.layers[-20:]: # unfreeze last 20 layers
layer.trainable = True


opt = Adam(learning_rate=INIT_LR / 10)
model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])


fine_history = model.fit(
aug.flow(trainX, trainY, batch_size=BS),
steps_per_epoch=len(trainX) // BS,
validation_data=(testX, testY),
validation_steps=len(testX) // BS,
epochs=EPOCHS // 2,
callbacks=[checkpoint, early]
)


print('[INFO] saving model to', MODEL_OUTPUT)
model.save(MODEL_OUTPUT, include_optimizer=False)
print('[INFO] training complete')


# optionally, save label binarizer mapping
import pickle
with open('output/labelbin.pickle', 'wb') as f:
pickle.dump(lb, f)


print('[INFO] saved label binarizer to output/labelbin.pickle')

Inference / Real-time detection — detect_mask_video.py
# detect_mask_video.py


box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
(startX, startY, endX, endY) = box.astype('int')


# ensure bounding boxes are within frame
startX = max(0, startX)
startY = max(0, startY)
endX = min(w - 1, endX)
endY = min(h - 1, endY)


face = frame[startY:endY, startX:endX]
if face.size == 0:
continue


face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
face = cv2.resize(face, (224, 224))
face = img_to_array(face)
face = preprocess_input(face)
face = np.expand_dims(face, axis=0)


# predict mask/no-mask
(mask, withoutMask) = maskNet.predict(face)[0]


# determine label and color
if mask > withoutMask:
label = 'MASK'
prob = mask
color = (0, 255, 0)
else:
label = 'NO MASK'
prob = withoutMask
color = (0, 0, 255)


label_text = f"{label}: {prob * 100:.2f}%"


# draw bounding box and label
cv2.putText(frame, label_text, (startX, startY - 10),
cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)


cv2.imshow('Face Mask Detector', frame)
key = cv2.waitKey(1) & 0xFF
if key == ord('q'):
break


vs.release()
cv2.destroyAllWindows()

Notes:

Download OpenCV DNN face detector files into the face_detector/ folder:

deploy.prototxt (network architecture)

res10_300x300_ssd_iter_140000.caffemodel (weights)

These are distributed with OpenCV examples and widely available — search for "res10_300x300_ssd_iter_140000.caffemodel".

You can change VIDEO_SOURCE to a video path instead of 0 if you want to process a file.

How to run (step-by-step)

Clone/copy the project folder.

Create a virtual environment and install dependencies:
python -m venv venv
source venv/bin/activate # or venv\Scripts\activate on Windows
pip install -r requirements.txt

Prepare the d

