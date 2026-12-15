# 🏪 Dükkânı bir "konteynere" koyuyoruz: her bilgisayarda aynı şekilde çalışsın.
#   docker build -t emlak-dukkani .
#   docker run -p 8000:8000 emlak-dukkani        → http://localhost:8000
FROM python:3.12-slim

WORKDIR /app

# Önce sadece bağımlılıklar: kod değişse bile bu katman önbellekten gelir (hızlı build)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY veri.py egit.py uygulama.py ./
RUN python egit.py                                   # model imaj oluşturulurken eğitilir

EXPOSE 8000
CMD ["uvicorn", "uygulama:app", "--host", "0.0.0.0", "--port", "8000"]
