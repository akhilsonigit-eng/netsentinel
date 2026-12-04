
from fastapi import FastAPI

# Initialize NetSentinel application
app = FastAPI(
    title="NetSentinel API",
    description="AI-Powered Network Intelligence Platform",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "project": "NetSentinel",
        "message": "NetSentinel Backend is running!"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "NetSentinel Backend"
    }
