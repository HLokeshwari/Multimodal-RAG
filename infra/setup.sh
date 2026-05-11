#!/bin/bash
# One-time Azure infrastructure setup for Pacca Doc Store.
# Run this locally with Azure CLI before the first CI/CD push.
# After running, copy the JSON output from the last command into
# the GitHub secret AZURE_CREDENTIALS.

set -e

# ── Fill in these values ──────────────────────────────────────────────────────
SUBSCRIPTION_ID="fa06ce29-ecbf-429a-8801-8c8aaed2fb33"
RESOURCE_GROUP="paccadocstore-rg"
ACR_NAME="paccadocstoreacr"   # globally unique, letters + numbers only
LOCATION="eastus"
ACA_ENV="paccadocstore-env"
# ─────────────────────────────────────────────────────────────────────────────

az account set --subscription "$SUBSCRIPTION_ID"

echo "==> Creating resource group..."
az group create --name "$RESOURCE_GROUP" --location "$LOCATION"

echo "==> Creating Azure Container Registry..."
az acr create \
  --name "$ACR_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --sku Basic \
  --admin-enabled true

echo "==> Creating Container Apps Environment..."
az containerapp env create \
  --name "$ACA_ENV" \
  --resource-group "$RESOURCE_GROUP" \
  --location "$LOCATION"

echo "==> Creating API Container Apps (dev + prod)..."
for APP in pacca-api-dev pacca-api-prod; do
  az containerapp create \
    --name "$APP" \
    --resource-group "$RESOURCE_GROUP" \
    --environment "$ACA_ENV" \
    --image mcr.microsoft.com/azuredocs/containerapps-helloworld:latest \
    --target-port 8000 \
    --ingress external \
    --registry-server "$ACR_NAME.azurecr.io" \
    --min-replicas 1 \
    --cpu 4 --memory 8Gi
done

echo "==> Creating UI Container Apps (dev + prod)..."
for APP in pacca-ui-dev pacca-ui-prod; do
  az containerapp create \
    --name "$APP" \
    --resource-group "$RESOURCE_GROUP" \
    --environment "$ACA_ENV" \
    --image mcr.microsoft.com/azuredocs/containerapps-helloworld:latest \
    --target-port 8501 \
    --ingress external \
    --registry-server "$ACR_NAME.azurecr.io" \
    --min-replicas 1 \
    --max-replicas 1 \
    --cpu 0.5 --memory 1Gi
done

echo "==> Creating service principal for GitHub Actions..."
echo "    Copy the JSON output below into GitHub secret: AZURE_CREDENTIALS"
echo ""
az ad sp create-for-rbac \
  --name "pacca-doc-store-cicd" \
  --role Contributor \
  --scopes "/subscriptions/$SUBSCRIPTION_ID/resourceGroups/$RESOURCE_GROUP" \
  --sdk-auth

echo ""
echo "==> Granting service principal AcrPush access..."
ACR_ID=$(az acr show --name "$ACR_NAME" --query id -o tsv)
SP_ID=$(az ad sp list --display-name "pacca-doc-store-cicd" --query "[0].appId" -o tsv)
az role assignment create --assignee "$SP_ID" --role AcrPush --scope "$ACR_ID"

echo ""
echo "==> Done. Next steps:"
echo "    1. Add the JSON above as GitHub secret AZURE_CREDENTIALS"
echo "    2. Add the remaining secrets listed in the README/plan"
echo "    3. Push to the 'dev' branch to trigger the first deployment"
