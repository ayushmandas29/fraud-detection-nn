#!/bin/bash
# ============================================================
# GCP Deployment Script
# Deploys the fraud detection model to Google Kubernetes Engine
# ============================================================

set -euo pipefail

# Configuration
PROJECT_ID="${GCP_PROJECT_ID:-your-gcp-project-id}"
REGION="${GCP_REGION:-us-central1}"
ZONE="${GCP_ZONE:-us-central1-a}"
CLUSTER_NAME="${GKE_CLUSTER:-fraud-detection-cluster}"
IMAGE_NAME="fraud-detection-nn"
GCR_HOSTNAME="gcr.io"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  Fraud Detection NN - GCP Deployment${NC}"
echo -e "${GREEN}============================================${NC}"

# Check prerequisites
echo -e "\n${YELLOW}[1/6] Checking prerequisites...${NC}"
command -v gcloud >/dev/null 2>&1 || { echo -e "${RED}gcloud CLI not found. Install: https://cloud.google.com/sdk${NC}"; exit 1; }
command -v docker >/dev/null 2>&1 || { echo -e "${RED}Docker not found.${NC}"; exit 1; }
command -v kubectl >/dev/null 2>&1 || { echo -e "${RED}kubectl not found.${NC}"; exit 1; }

# Set GCP project
echo -e "\n${YELLOW}[2/6] Configuring GCP project: ${PROJECT_ID}${NC}"
gcloud config set project "${PROJECT_ID}"
gcloud config set compute/zone "${ZONE}"

# Build Docker image
echo -e "\n${YELLOW}[3/6] Building Docker image...${NC}"
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo "latest")
FULL_IMAGE="${GCR_HOSTNAME}/${PROJECT_ID}/${IMAGE_NAME}"

docker build \
    --target production \
    -t "${FULL_IMAGE}:${GIT_SHA}" \
    -t "${FULL_IMAGE}:latest" \
    .

echo -e "${GREEN}Image built: ${FULL_IMAGE}:${GIT_SHA}${NC}"

# Push to GCR
echo -e "\n${YELLOW}[4/6] Pushing to Google Container Registry...${NC}"
gcloud auth configure-docker --quiet
docker push "${FULL_IMAGE}:${GIT_SHA}"
docker push "${FULL_IMAGE}:latest"

# Update K8s manifests
echo -e "\n${YELLOW}[5/6] Updating Kubernetes manifests...${NC}"
sed -i.bak "s|IMAGE_TAG|${GIT_SHA}|g" gcp/kubernetes/deployment.yaml
sed -i.bak "s|GCR_HOSTNAME|${GCR_HOSTNAME}|g" gcp/kubernetes/deployment.yaml
sed -i.bak "s|PROJECT_ID|${PROJECT_ID}|g" gcp/kubernetes/deployment.yaml
sed -i.bak "s|IMAGE_NAME|${IMAGE_NAME}|g" gcp/kubernetes/deployment.yaml

# Deploy to GKE
echo -e "\n${YELLOW}[6/6] Deploying to GKE...${NC}"
gcloud container clusters get-credentials "${CLUSTER_NAME}" --zone "${ZONE}"

kubectl apply -f gcp/kubernetes/deployment.yaml
kubectl apply -f gcp/kubernetes/service.yaml

# Restore original manifests
mv gcp/kubernetes/deployment.yaml.bak gcp/kubernetes/deployment.yaml

# Wait for rollout
echo -e "\n${YELLOW}Waiting for deployment to complete...${NC}"
kubectl rollout status deployment/fraud-detection-api --timeout=300s

# Get service URL
echo -e "\n${GREEN}============================================${NC}"
echo -e "${GREEN}  ✅ Deployment Successful!${NC}"
echo -e "${GREEN}============================================${NC}"

EXTERNAL_IP=$(kubectl get service fraud-detection-service -o jsonpath='{.status.loadBalancer.ingress[0].ip}' 2>/dev/null || echo "pending")
echo -e "Service URL: http://${EXTERNAL_IP}:8080"
echo -e "Health:      http://${EXTERNAL_IP}:8080/health"
echo -e "Docs:        http://${EXTERNAL_IP}:8080/docs"
echo -e "Image:       ${FULL_IMAGE}:${GIT_SHA}"
