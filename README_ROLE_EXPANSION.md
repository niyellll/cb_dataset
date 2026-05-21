# Role Expansion Experiment

Folder/file ini dibuat sebagai versi **terpisah** dari dataset utama. Tujuannya untuk mencoba kategori role tambahan tanpa menggabungkan atau menimpa dataset awal.

## Role yang ditambahkan

- AI Engineer
- ML Engineer
- Front End Developer
- Back End Developer
- Full-Stack Developer
- Mobile Developer
- Project Management

## File penting

- `src/generate_role_expansion_dataset.py` — generator dataset eksperimen.
- `data/processed/Dataset_Role_Expansion_V1.csv` — dataset role expansion terpisah.
- `src/dashboard_role_expansion.py` — dashboard Streamlit khusus dataset role expansion.

## Cara menjalankan lokal

```bash
python src/generate_role_expansion_dataset.py
streamlit run src/dashboard_role_expansion.py
```

## Catatan metodologis

Dataset ini diberi kolom `Data_Source = Synthetic_Role_Expansion`. Artinya data ini digunakan untuk eksperimen coverage role, dashboard, dan baseline awal. Dataset ini **tidak boleh diklaim sebagai data CV asli penuh** dan belum digabung dengan dataset utama.

Jika ingin digabung ke dataset utama nanti, lakukan dulu:

1. Standarisasi label/category.
2. Deduplication.
3. Penambahan kolom sumber data.
4. Validasi distribusi dan kualitas teks.
5. Dokumentasi bahwa sebagian data adalah synthetic augmentation.
