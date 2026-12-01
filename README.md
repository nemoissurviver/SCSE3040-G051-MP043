
# Parcel Delivery Time Prediction

## Project Overview
This project predicts parcel delivery time using a trained Machine Learning model. It uses shipment details such as distance, weight, hub backlog, destination, and service type to estimate delivery time in days.

The model is served through a FastAPI application and deployed using Docker and Kubernetes.

## Technologies Used
- Python
- Machine Learning
- FastAPI
- Docker
- Kubernetes
- Scikit-learn

## Project Structure

```text
SCSE3040-G051-MP043/
├── app/
├── data/
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
├── models/
├── reports/
├── src/
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
```

## Docker Setup

Build the Docker image:

```bash
docker build -t mp043-api:1.0 .
```

Run the application:

```bash
docker run -d --name mp043-test -p 8000:8000 mp043-api:1.0
```

Open API documentation:

http://localhost:8000/docs

## Kubernetes Deployment

Make sure Docker Desktop and its Kubernetes cluster are running.

Apply the deployment:

```bash
kubectl apply -f k8s/deployment.yaml
```

Apply the service:

```bash
kubectl apply -f k8s/service.yaml
```

Check the deployment:

```bash
kubectl get deployments
kubectl get pods
kubectl get services
```

## Access the API

Start port forwarding:

```bash
kubectl port-forward service/mp043-svc 8080:80
```

Open Swagger documentation:

http://localhost:8080/docs

## Health Check

Endpoint:

`GET /health`

Test using:

```bash
curl http://localhost:8080/health
```

Expected response:

```json
{
  "status": "healthy",
  "model": "loaded"
}
```

## Prediction API

Endpoint:

`POST /predict`

Example request:

```json
{
  "distance_km": 120.5,
  "weight_kg": 2.5,
  "hub_backlog": 300,
  "pin_code_tier": 2,
  "declared_value_rs": 1500,
  "transfers": 1,
  "service": "standard",
  "destination": "urban"
}
```

Example response:

```json
{
  "predicted_delivery_days": 4.03,
  "unit": "days"
}
```

## Kubernetes Configuration

| Configuration | Value |
|---|---|
| Deployment | mp043-api |
| Replicas | 3 |
| Container Port | 8000 |
| Service | mp043-svc |
| Service Type | NodePort |
| NodePort | 30080 |

## Deployment Verification

The deployment was tested successfully.

- Kubernetes node status: Ready
- Deployment replicas: 3/3 available
- All three pods: Running
- Health endpoint: Healthy
- Prediction endpoint: HTTP 200 OK
- Sample prediction: 4.03 days

## Deployment Verification

The Kubernetes deployment was verified using the following commands:

- kubectl get nodes
- kubectl get pods
- kubectl get deployments
- kubectl get services

All three application replicas reached the Running state.
The health endpoint returned a healthy status, and the prediction API
was tested successfully through Swagger UI.

## API Testing

The FastAPI application can be tested using Swagger UI.

1. Start the Kubernetes port-forward:
   kubectl port-forward service/mp043-svc 8080:80

2. Open http://localhost:8080/docs in a browser.

3. Use the POST /predict endpoint with sample delivery details.

4. Verify that the API returns the predicted delivery time in days.

5. Check the /health endpoint to confirm that the model is loaded.

## Troubleshooting

- If Docker is unavailable, ensure Docker Desktop is running.
- If Kubernetes pods are pending, check node status using kubectl get nodes.
- If the API is inaccessible, verify the Kubernetes service using kubectl get services.
- If port 8080 is busy, use another local port for port-forwarding.
- Check application logs using kubectl logs deployment/mp043-api.

## Project Maintenance

For future maintenance:

- Keep Python dependencies updated in requirements.txt.
- Rebuild the Docker image after application dependency or code changes.
- Verify Kubernetes pod health after deployment updates.
- Review application logs when investigating API issues.
- Test the prediction and health endpoints after changes.
