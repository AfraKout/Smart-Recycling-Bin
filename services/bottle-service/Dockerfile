# À construire depuis la RACINE du dépôt (le service a besoin de shared/) :
#   docker build -f services/bottle-service/Dockerfile -t bottle-service .
FROM python:3.11-slim
WORKDIR /app
COPY services/bottle-service/requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY shared/ shared/
COPY services/bottle-service/ services/bottle-service/
EXPOSE 8003
CMD ["uvicorn", "app:app", "--app-dir", "services/bottle-service", "--host", "0.0.0.0", "--port", "8003"]
