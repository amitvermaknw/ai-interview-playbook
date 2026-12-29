from fastapi import FastAPI, APIRouter
from pydantic import BaseModel
import uvicorn

#With API router
order_router = APIRouter(prefix="/v1/api", tags=["agents"])
order_router.post("/classifier")
def handle_cl_req(req: any):
    return {
        "status": 200
    }

app = FastAPI()
app.include_router(order_router)

@app.post("/health")
def handle_root(req: any):
    return {
        "status": "success"
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)




