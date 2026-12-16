
from fastapi import FastAPI

from backend.core.config import settings

# API routers
from backend.api.health import router as health_router
from backend.api.prediction import router as prediction_router
from backend.api.incidents import router as incidents_router

# ==========================================
# 1. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "AI-Powered Network Intelligence "
        "& Predictive Maintenance Platform"
    ),
    version=settings.PROJECT_VERSION,
    debug=settings.DEBUG
)


# ==========================================
# 2. ROOT ENDPOINT
# ==========================================

@app.get("/", tags=["Root"])
def root():

    return {
        "project": settings.PROJECT_NAME,
        "message": "NetSentinel Backend is running!",
        "version": settings.PROJECT_VERSION,
        "status": "running"
    }


# ==========================================
# 3. HEALTH CHECK ROUTER
# ==========================================

app.include_router(
    health_router,
    prefix=settings.API_V1_PREFIX
)


# ==========================================
# 4. PREDICTION ROUTER
# ==========================================

app.include_router(
    prediction_router,
    prefix=settings.API_V1_PREFIX
)


# ==========================================
# 5. APPLICATION STATUS
# ==========================================

@app.get("/api/status", tags=["Status"])
def application_status():

    return {
        "project": settings.PROJECT_NAME,
        "version": settings.PROJECT_VERSION,
        "environment": settings.ENVIRONMENT,
        "status": "operational",
        "modules": {
            "health_api": "registered",
            "prediction_api": "registered"
        }
    }


# API routers

# ==========================================
# 1. CREATE FASTAPI APPLICATION
# ==========================================
app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "AI-Powered Network Intelligence "
        "& Predictive Maintenance Platform"
    ),
    version=settings.PROJECT_VERSION,
    debug=settings.DEBUG
)


# ==========================================
# 2. ROOT ENDPOINT
# ==========================================

@app.get("/", tags=["Root"])
def root():
    return {
        "project": settings.PROJECT_NAME,
        "message": "NetSentinel Backend is running!",
        "version": settings.PROJECT_VERSION,
        "status": "running"
    }


# ==========================================
# 3. REGISTER API ROUTERS
# ==========================================

app.include_router(
    health_router,
    prefix=settings.API_V1_PREFIX
)

app.include_router(
    prediction_router,
    prefix=settings.API_V1_PREFIX
)

app.include_router(
    incidents_router,
    prefix=settings.API_V1_PREFIX
)


# ==========================================
# 4. APPLICATION STATUS
# ==========================================

@app.get("/api/status", tags=["Status"])
def application_status():
    return {
        "project": settings.PROJECT_NAME,
        "version": settings.PROJECT_VERSION,
        "environment": settings.ENVIRONMENT,
        "status": "operational",
        "modules": {
            "health_api": "registered",
            "prediction_api": "registered",
            "incident_api": "registered"
        }
    }
