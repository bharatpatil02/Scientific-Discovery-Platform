from fastapi import FastAPI

app = FastAPI(
    title="AI Scientific Discovery API",
    version="1.0"
)

@app.get("/")
def home():

    return {
        "message": "AI Scientific Discovery API Running"
    }