# ComputerVision_LAB

Program face recognition karakter One Piece memakai Haar Cascade (deteksi wajah) dan LBPH (pengenalan wajah) dari OpenCV.

## Struktur folder

```
ComputerVision_LAB/
├── main.py
├── requirements.txt
├── dataset/          # satu folder per karakter, isinya gambar .jpg/.jpeg/.png
│   ├── Luffy/
│   ├── Zoro/
│   └── ...
├── haarcascade/
│   └── haarcascade_frontalface_default.xml
├── model/            # hasil training disimpan di sini
└── test/             # contoh gambar untuk menu Predict
```

## Instalasi

Butuh Python 3 (sudah dites di Python 3.12).

1. Buat virtual environment:

   ```
   python -m venv .venv
   ```

2. Aktifkan virtual environment:

   - PowerShell: `.\.venv\Scripts\Activate.ps1`
   - CMD: `.venv\Scripts\activate.bat`
   - macOS/Linux: `source .venv/bin/activate`

3. Install dependency:

   ```
   pip install -r requirements.txt
   ```

   Program ini butuh `opencv-contrib-python`, bukan `opencv-python` biasa, karena `cv2.face` (LBPH) hanya ada di paket contrib. Kalau `opencv-python` sudah terinstall, uninstall dulu supaya tidak bentrok.

## Cara menjalankan

Jalankan dari folder project, karena path `dataset/`, `haarcascade/`, dan `model/` dibaca relatif terhadap folder saat ini:

```
python main.py
```

Untuk menampilkan print tambahan (info dataset, info training, gambar yang wajahnya gagal terdeteksi, pesan `[INFO]`, dan LBPH distance), jalankan dengan verbose:

```
python main.py -v
```

atau

```
python main.py --verbose
```

Tanpa verbose, program hanya menampilkan menu, hasil (akurasi atau prediksi), dan pesan error.

## Menu

```
Menu:
1. Train and test model
2. Predict
3. Exit
```

1. **Train and test model**: membagi dataset per karakter menjadi 80% train dan 20% test (seed acak tetap, jadi hasilnya konsisten), melatih model LBPH, menyimpannya ke `model/nakama_model.yml` dan `model/nakama_labels.npy`, lalu menampilkan rata-rata akurasi pada data test.
2. **Predict**: memuat model yang sudah disimpan, meminta absolute path gambar, lalu menampilkan nama karakter dan confidence. Gambar hasilnya muncul di jendela baru dengan bounding box dan nama. Tekan tombol apa saja di jendela itu untuk menutupnya. Jalankan menu 1 dulu sebelum memakai menu ini.

   Contoh input:

   ```
   Input path for image to predict (absolute path) >> C:\path\ke\ComputerVision_LAB\test\Luffy.jpg
   ```

3. **Exit**: keluar dari program.
