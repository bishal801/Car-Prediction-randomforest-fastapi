from pydantic import BaseModel,Field
from enum import Enum
class FuelType(str,Enum):
    petrol= "Petrol"
    diesel= "Diesel"
    Cng= "CNG"

class SellerType(str,Enum):
    dealer = "Dealer"
    individual = "Individual"

class TransmissionType(str,Enum):
    manual = "Manual"
    automatic = "Automatic"

class CarFeatures(BaseModel):
    Car_Name: str = Field(examples=["ritz"])

    Year: str = Field(...,examples=[2010]) 
    Present_Price: float = Field(...,examples=[3.35])
    Kms_Driven: int = Field(...,examples=[50000])
    Fuel_Type: FuelType
    Seller_Type: SellerType 
    Transmission: TransmissionType
    Owner: int = Field(...,ge=0,le=3,examples=[1],description="Number of owners")



class PredictionResponse(BaseModel):
    prediction_price: float