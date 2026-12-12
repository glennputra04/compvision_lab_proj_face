import sys
import cv2
import numpy as np
import os
import random

# Jalankan dengan "python main.py -v" atau "--verbose" untuk menampilkan print tambahan
VERBOSE = "-v" in sys.argv or "--verbose" in sys.argv


def log(*args, **kwargs):
    # Print tambahan (di luar output soal), hanya muncul kalau verbose nyala
    if VERBOSE:
        print(*args, **kwargs)


haar_path = os.path.join(
    "haarcascade",
    "haarcascade_frontalface_default.xml"
)
haar_cascade = cv2.CascadeClassifier(haar_path)

if haar_cascade.empty():
    print("Failed to load Haar Cascade")
else:
    log("Haar Cascade ready")

recognizer = cv2.face.LBPHFaceRecognizer_create(
    radius=2,
    neighbors=8,
    grid_x=8,
    grid_y=8
)


def split_dataset():
    train_data = []
    test_data = []

    # set random seed supaya hasil suffle konsisten
    random.seed(16)
    
    # Ambil semua folder person di dalam dataset
    persons = sorted(os.listdir("dataset"))

    for person in persons:
        person_path = os.path.join("dataset", person)

        if not os.path.isdir(person_path):
            continue

        # Ambil semua gambar milik person
        images = []

        for filename in sorted(os.listdir(person_path)):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                image_path = os.path.join(person_path, filename)
                images.append(image_path)

        # Randomize gambar untuk setiap person
        random.shuffle(images)

        # Hitung 80%
        split_index = int(len(images) * 0.8)

        # Array slicing (80% train, 20% test)
        train_images = images[:split_index]
        test_images = images[split_index:]

        # Simpan path + nama person
        for image in train_images:
            train_data.append((image, person))

        for image in test_images:
            test_data.append((image, person))

        log(f"{person}:")
        log(f"  Total : {len(images)}")
        log(f"  Train : {len(train_images)}")
        log(f"  Test  : {len(test_images)}")

    log("\nDATASET SPLIT")
    log(f"Total training data : {len(train_data)}")
    log(f"Total testing data  : {len(test_data)}")

    return train_data, test_data

def detect_face(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.03, minNeighbors=4)
    # Skip gambar jika wajah tidak terdeteksi
    if len(faces) == 0:
        return None

    largest_face = max(faces, key=lambda rect: rect[2] * rect[3])

    x, y, w, h = largest_face
    face_region = gray[y:y+h, x:x+w]

    return face_region

# Train Model
def train_model(face_region_train):
    if len(face_region_train) == 0:
        print("No training faces available.")
        return False

    # Ubah nama person ke label numerik
    person_names = sorted(set(person for _, person in face_region_train))
    label_map = {
        person: label for label, person in enumerate(person_names)
    }

    faces = []
    labels = []

    for face_region, person in face_region_train:
        # Pastikan gambar dalam format grayscale
        if len(face_region.shape) == 3:
            face_region = cv2.cvtColor(
                face_region,
                cv2.COLOR_BGR2GRAY
            )
        # LBPH perlu gambar grayscale berukuran konsisten
        face = cv2.resize(face_region, (200, 200))
        faces.append(face)
        labels.append(label_map[person])

    recognizer.train(
        faces,
        np.array(labels, dtype=np.int32)
    )

    os.makedirs("model", exist_ok=True)

    # Simpan trained model
    recognizer.save(os.path.join("model", "nakama_model.yml"))

    # Simpan mapping label
    np.save(
        os.path.join("model", "nakama_labels.npy"),
        np.array(person_names)
    )

    log("Model training completed.")
    log(f"Total training faces: {len(faces)}")
    log(f"Total people recognized: {len(person_names)}")
    log("Model saved to model/nakama_model.yml")
    return True

def predict_test(face_region_test):
    if len(face_region_test) == 0:
        print("No testing faces available.")
        return False

    recognizer.read(os.path.join("model", "nakama_model.yml"))
    person_names = np.load(os.path.join("model", "nakama_labels.npy"), allow_pickle=True)

    correct_dictionary = {}
    total_dictionary = {}

    for _, person in face_region_test:
        correct_dictionary[person] = 0
        total_dictionary[person] = 0

    for face_region, actual_person in face_region_test:
        if len(face_region.shape) == 3:
            face_region = cv2.cvtColor(
                face_region,
                cv2.COLOR_BGR2GRAY
            )

        face = cv2.resize(face_region, (200, 200))

        label, _ = recognizer.predict(face)
        predicted_person = person_names[label]
        total_dictionary[actual_person] += 1

        if predicted_person == actual_person:
            correct_dictionary[actual_person] += 1

    total_test = sum(total_dictionary.values())
    total_acc = 0
    total_person = 0
    for person, count in correct_dictionary.items():
        average_person = count / total_dictionary[person] if total_dictionary[person] > 0 else 0
        total_acc += average_person
        total_person += 1

    macro_accuracy = total_acc / total_person if total_person > 0 else 0

    log(f"Test images evaluated: {total_test}")
    print(f"Average accuracy: {macro_accuracy:%}")
    return True

def menu_one():
    train_data, test_data = split_dataset()

    face_region_train = []
    face_region_test = []
    failed_detections = []

    for image_path, person in train_data:
        face_region = detect_face(image_path)
        if face_region is not None:
            face_region_train.append((face_region, person))
        else:
            failed_detections.append((image_path, person))

    for image_path, person in test_data:
        face_region = detect_face(image_path)
        if face_region is not None:
            face_region_test.append((face_region, person))
        else:
            failed_detections.append((image_path, person))

    for image_path, person in failed_detections:
        log(f"Failed to detect face in {image_path} for person {person}")

    if train_model(face_region_train):
        predict_test(face_region_test)
    else :
        print("Training failed. Cannot proceed to testing.")

def menu_two():
    model_path = os.path.join("model", "nakama_model.yml")
    labels_path = os.path.join("model", "nakama_labels.npy")

    # Cek apakah saved model ada
    if not os.path.isfile(model_path) or not os.path.isfile(labels_path):
        print("\n[ERROR] Saved model not found.")
        print("Please train the model first using Menu 1.")
        return

    # load saved model
    try:
        recognizer.read(model_path)
        person_names = np.load(
            labels_path,
            allow_pickle=True
        )
        log("\n[INFO] Saved model loaded successfully.")
    except Exception as e:
        print(f"\n[ERROR] Failed to load saved model: {e}")
        return

    # meminta user untuk input path gambar yang akan diprediksi
    image_path = input(
        "Input path for image to predict (absolute path) >> "
    ).strip().strip('"').strip("'")

    # Validasi path gambar
    if not image_path:
        print("[ERROR] Image path cannot be empty.")
        return

    if not os.path.isabs(image_path):
        print("[ERROR] Please input an absolute path.")
        return

    if not os.path.isfile(image_path):
        print("[ERROR] Image file not found.")
        return

    log("[INFO] Image path received successfully.")

    # Detect face
    image = cv2.imread(image_path)

    if image is None:
        print("[ERROR] Failed to read image. Make sure the file is a valid image.")
        return

    if haar_cascade.empty():
        print("[ERROR] Haar Cascade could not be loaded.")
        return
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.03, minNeighbors=4)

    if len(faces) == 0:
        print("[ERROR] No face detected in the image.")
        return

    log("[INFO] Face detected successfully.")

    # Get the largest detected face and its coordinates
    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    # Extract face region
    face_region = gray[y:y+h, x:x+w]
    # Predict identity
    face = cv2.resize(face_region, (200, 200))
    label, confidence = recognizer.predict(face)

    if label < 0 or label >= len(person_names):
        print("[ERROR] Invalid prediction label.")
        return

    predicted_person = str(person_names[label])
    # Convert LBPH distance into estimated confidence percentage
    confidence_percentage = max(0, min(100, 100 - float(confidence)))
    # Draw bounding box
    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )
    # Draw predicted name and confidence
    result_text = f"{predicted_person} {confidence_percentage:.2f}%"
    cv2.putText(
        image,
        result_text,
        (x, max(y - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )
    # Print prediction result
    log("\nPREDICTION RESULT")
    log(f"Predicted person : {predicted_person}")
    log(f"Confidence       : {confidence_percentage:.2f}%")
    log(f"LBPH distance    : {confidence:.2f}")

    window_name = "Predict Result"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def menu_three():
    cv2.destroyAllWindows()
    print("Nakama-tachi, sayonara.")
    sys.exit()
    
def main() :
    while True:
        print("")
        print("Menu:")
        print("1. Train and test model")
        print("2. Predict")
        print("3. Exit")

        choice = input("Input your choice >> ")

        if choice == '1':
            menu_one()
        elif choice == '2':
            menu_two()
        elif choice == '3':
            menu_three()
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()