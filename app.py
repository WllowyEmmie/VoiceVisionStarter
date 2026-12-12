from fastapi import FastAPI

app = FastAPI(title="Voice and Vision Starter")


@app.get('/health')
def health():
    return {'status': 'ok'}
