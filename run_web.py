"""Start the flika (George's Edition) showcase web app on http://127.0.0.1:8268 (local only).

The web app reads the source tree; it does not import or start the flika PyQt application.
Run: python run_web.py   (needs: pip install -r requirements-web.txt)
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("web.app:app", host="127.0.0.1", port=8268)
