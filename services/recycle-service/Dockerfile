# À construire depuis la RACINE du dépôt (le service a besoin de shared/) :
#   docker build -f services/recycle-service/Dockerfile -t recycle-service .
FROM python:3.11-slim
WORKDIR /app
COPY services/recycle-service/requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY shared/ shared/
COPY services/recycle-service/ services/recycle-service/
EXPOSE 8002
CMD ["uvicorn", "app:app", "--app-dir", "services/recycle-service", "--host", "0.0.0.0", "--port", "8002"]
