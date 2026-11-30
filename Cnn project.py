import tensorflow as tf
import matplotlib.pyplot as plt

# Load Dataset
train = tf.keras.utils.image_dataset_from_directory(
    'fruits',
    image_size=(64, 64),
    batch_size=16,
    validation_split=0.2,
    subset='training',
    seed=42
)

test = tf.keras.utils.image_dataset_from_directory(
    'fruits',
    image_size=(64, 64),
    batch_size=16,
    validation_split=0.2,
    subset='validation',
    seed=42
)

# CNN Model
model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255),
    tf.keras.layers.Conv2D(16, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Training
model.fit(train, validation_data=test, epochs=5)

# Prediction
images, labels = next(iter(test))
prediction = model.predict(images[:1]).argmax()
for images, labels in test:
    for i in range(len(labels)):
        if test.class_names[labels[i]] == "banana":
            prediction = model.predict(images[i:i+1])
            print("Detected:", test.class_names[prediction.argmax()])
            break
    else:
        continue
    break

import matplotlib.pyplot as plt

plt.imshow(images[i].numpy().astype("uint8"))
plt.title("Detected: " + test.class_names[prediction.argmax()])
plt.axis("off")
plt.show()

names = train.class_names
print("Predicted Fruit:", names[prediction])
print("Actual Fruit:", names[labels[0].numpy()])

# Graph
plt.imshow(images[0].numpy().astype('uint8'))
plt.title("Predicted: " + names[prediction])
plt.axis('off')
plt.show()