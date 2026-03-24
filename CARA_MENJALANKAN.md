# Cara Menjalankan Ulasan Grab

## Windows

### Opsi cepat

Klik dua kali `run_windows.bat`, atau jalankan di Command Prompt:

```bat
cd path\ke\ulasan_grab
run_windows.bat
```

Script ini akan:

1. Membuat `.venv` jika belum ada.
2. Mengaktifkan virtual environment.
3. Meng-upgrade `pip`.
4. Meng-install semua dependency dari `requirements-local.txt`.
5. Menjalankan aplikasi Flask.

Setelah aktif, buka browser ke:

```text
http://127.0.0.1:5000
```

### Opsi manual

```bat
cd path\ke\ulasan_grab
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-local.txt
python run.py
```

Jika `py -3.11` tidak tersedia, gunakan `py -3` atau `python`.

## macOS / Linux

```bash
cd "/Users/macbook/Dokuments/skripsi/20252/FIRTI HAERANI A MIDANI/ulasan_grab"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-local.txt
python run.py
```

Lalu buka:

```text
http://127.0.0.1:5000
```

## Catatan

- File utama untuk menjalankan aplikasi adalah `run.py`.
- Target Python lokal: `3.11.10`
- Database SQLite lokal akan dibuat otomatis dengan nama `ulasan_grab.db`.
- Host default: `127.0.0.1`
- Port default: `5000`
- Mode debug default aktif.
- `requirements.txt` berisi dependency inti yang dipin.
- `requirements-local.txt` berisi dependency yang dipin penuh untuk meniru lingkungan pengembangan.

Setelah aplikasi terbuka, gunakan menu:

- `Dashboard`: import dataset, input manual, hapus seluruh dataset, dan latih model.
- `Hasil`: melihat detail proses pelatihan dan visualisasi.
- `Uji Model`: menguji komentar baru dengan model terakhir yang sudah dilatih.

Jika ingin mengganti host/port, gunakan environment variable:

### Windows

```bat
set FLASK_RUN_HOST=0.0.0.0
set FLASK_RUN_PORT=8000
python run.py
```

### macOS / Linux

```bash
export FLASK_RUN_HOST=0.0.0.0
export FLASK_RUN_PORT=8000
python run.py
```
