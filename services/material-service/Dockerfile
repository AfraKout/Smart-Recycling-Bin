# À construire depuis la RACINE du dépôt (le service a besoin de shared/) :
#   docker build -f services/material-service/Dockerfile -t material-service .
FROM python:3.11-slim
WORKDIR /app
COPY services/material-service/requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY shared/ shared/
COPY services/material-service/ services/material-service/
EXPOSE 8001
CMD ["uvicorn", "app:app", "--app-dir", "services/material-service", "--host", "0.0.0.0", "--port", "8001"]
