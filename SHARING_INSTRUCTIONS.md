# 📤 How to Share Your RAG Project

Your project is now a professional-grade RAG system! Because it contains AI models, it is very large (~10GB). Here is the best way to send it to a friend:

## Option 1: The "Lightweight" Way (Recommended)
This sends only the code. Your friend will then run a script to automatically download the models on their own computer.

1.  **Create a ZIP file** of the project folder, but **EXCLUDE** these heavy folders:
    *   ❌ `models/` (10 GB)
    *   ❌ `rag_env/` (Virtual Environment)
    *   ❌ `__pycache__/`
    *   ❌ `logs/` and `cache/`
2.  **Send the ZIP** to your friend (it will be very small, only a few MBs).
3.  **Tell your friend to:**
    *   Extract the ZIP.
    *   Run `scripts\run_all.bat`.
    *   The app will automatically detect missing models and download them for them (requires internet for the first run).

---

## Option 2: The "Full Package" Way (USB Drive)
Use this if your friend doesn't have internet or you want it to work instantly.

1.  **Copy the entire folder** to a USB Drive (Needs at least 16GB free).
2.  **Delete these folders** before copying to save space:
    *   ❌ `rag_env/` (This must be recreated on their PC anyway).
    *   ❌ `__pycache__`
    *   ❌ `logs/`
3.  **On your friend's PC**:
    *   They just need to run `scripts\run_all.bat`.
    *   It will install the libraries and then start immediately using your copied models.

---

## ⚠️ Important Note
Your friend must have **Python** installed on their computer for the `run_all.bat` script to work!

---

### Need a "Ready-to-Share" Zip?
I've created a script for you called `prepare_share_zip.py`. You can run it, and it will automatically create a clean ZIP file for you (without the 10GB models) that you can easily email or upload!

Would you like me to run that script for you now?
