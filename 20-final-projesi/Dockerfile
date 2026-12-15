# 🎨 Çizim tahmin uygulaması konteynerde
#   docker build -t cizim-tahmin .
#   docker run -p 8000:8000 cizim-tahmin        → http://localhost:8000
FROM python:3.12-slim
WORKDIR /app
# PyTorch'un sadece CPU sürümü: imaj çok daha küçük olur
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy pillow fastapi "uvicorn[standard]" matplotlib
COPY cizimler.py egitim.py tahmin_uygulamasi.py ./
RUN python egitim.py
EXPOSE 8000
CMD ["uvicorn", "tahmin_uygulamasi:app", "--host", "0.0.0.0", "--port", "8000"]
