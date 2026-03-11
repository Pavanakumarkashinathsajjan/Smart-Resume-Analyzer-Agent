"""
Main entry point for Smart Resume Analyzer Agent.
Run with: python main.py  OR  uvicorn main:app --reload
"""

import uvicorn
from api.app import app
from config import config

if __name__ == "__main__":
    uvicorn.run(
        "api.app:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG,
        log_level="info",
    )
