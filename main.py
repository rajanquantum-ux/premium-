from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel,Field,computed_field,field_validator
from typing import Literal,Annotated
import pickle
import pandas as pd

# Import the ml model
with open('model.pkl' ,'rb') as f:
    model = pickle.load(f)

app = FastAPI()

tier_1_cities = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune"]
tier_2_cities = [
    "Jaipur", "Chandigarh", "Indore", "Lucknow", "Patna", "Ranchi", "Visakhapatnam", "Coimbatore",
    "Bhopal", "Nagpur", "Vadodara", "Surat", "Rajkot", "Jodhpur", "Raipur", "Amritsar", "Varanasi",
    "Agra", "Dehradun", "Mysore", "Jabalpur", "Guwahati", "Thiruvananthapuram", "Ludhiana", "Nashik",
    "Allahabad", "Udaipur", "Aurangabad", "Hubli", "Belgaum", "Salem", "Vijayawada", "Tiruchirappalli",
    "Bhavnagar", "Gwalior", "Dhanbad", "Bareilly", "Aligarh", "Gaya", "Kozhikode", "Warangal",
    "Kolhapur", "Bilaspur", "Jalandhar", "Noida", "Guntur", "Asansol", "Siliguri"
]

# pydantic model to validata incoming data  
class UserInput(BaseModel):
    age: Annotated[int,Field(...,gt=0,lt = 120,description="Enter your age")]
    weight:Annotated[float,Field(...,gt=0,description="Enter your weight")]
    height:Annotated[float,Field(...,gt=0,description="Enter your height")]
    income_lpa:Annotated[float,Field(...,gt=0,description="Enter your Annual Income")]
    smoker:Annotated[bool,Field(...,description="Enter wheter you smokes")]
    city:Annotated[str,Field(...,description="Enter your city")]
    occupation:Annotated[Literal['retired','freelancer','student', 'government_job',
       'business_owner','unemployed','private_job'],Field(...,description="Enter your occupation")]


    @computed_field
    @property
    def bmi(self) ->float:
        bmi = self.weight/(self.height**2)
        return bmi

    @computed_field
    @property
    def lifestyle_risk(self) -> str:
        if self.smoker and self.bmi>30:
            return "high"
        elif self.smoker and self.bmi>27:
            return "medium"
        else:
            return "low"    
    @computed_field
    @property
    def age_group(self) -> str:
        if self.age < 25:
            return "young"
        elif self.age < 45:
            return "adult"
        elif self.age < 60:
            return "middle_aged"
        return "senior"
    
    @computed_field
    @property
    def city_tier(self) -> int:
        if self.city in tier_1_cities:
            return 1
             
        elif self.city in tier_2_cities:
            return 2
       
        else:
            return 3  



@app.post('/predict')
def predict_premium(data:UserInput):

    input_df = pd.DataFrame([{
        'bmi':data.bmi,
        'age_group':data.age_group,
        'lifestyle_risk':data.lifestyle_risk,   
        'city_tier':data.city_tier,
        'income_lpa':data.income_lpa,
        'occupation':data.occupation    
    }]) # now this becomes an input which we'll send to our ml model to predict
    prediction = model.predict(input_df)[0]

    # return JSONResponse(status_code=200,content={'predicted_category':prediction})  

# now we've got an api , now lets see how we can connect our frontend with interact our api.

    probs = model.predict_proba(input_df)[0]
    classes = model.classes_
    prediction = classes[probs.argmax()]
    return JSONResponse(status_code=200,content={"response": {
            "predicted_category": str(prediction),
            "confidence": round(float(probs.max()), 4),
            "class_probabilities": {
                str(c): round(float(p), 4) for c, p in zip(classes, probs)
            },
        }
    },
)











