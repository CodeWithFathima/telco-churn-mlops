FROM python:3.11-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/app.py src/data_cleaning.py ./src/
COPY models/preprocessor.joblib models/model.joblib ./models/
EXPOSE 8000
CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]