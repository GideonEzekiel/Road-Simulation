from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from simulation import quarter_car, extract_features
from scipy.integrate import solve_ivp

app = FastAPI(title="Road Simulation API")

class SimulationInput(BaseModel):
    road_type: str
    depth: float
    width: float

@app.get("/status") #health check
def status(): 
    return {"status: API is running"}

@app.post("/simulate") #endpoint
def simulate(input: SimulationInput):
    if input.road_type not in ["smooth", "pothole", "speed_bump", "crack"]:
        return {"error: Invalid road type"}
    #solving the ODE
    sol = solve_ivp(quarter_car, 
                   (0,3), 
                   [0, 0, 0, 0],
                   args=(input.road_type, input.depth, input.width),
                   t_eval=input.t_eval)
    
    body_velocity = sol.y[1]
    body_acceleration = np.gradient(body_velocity, t_eval)
    features = extract_features(body_acceleration, t_eval)

    return {
        "road_type": input.road_type,
        "body_acceleration": body_acceleration.tolist(),
        "features": features
    }