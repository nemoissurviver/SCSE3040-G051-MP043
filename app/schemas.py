
from pydantic import BaseModel, Field, ConfigDict


class ParcelPredictionRequest(BaseModel):
    """
    Request schema for parcel delivery prediction.

    Validates all incoming parcel information
    before it reaches the machine learning model.
    """

    # Reject any field that is not defined below
    model_config = ConfigDict(extra="forbid")

    # 1. Distance to destination in kilometres
    distance_km: float = Field(...)

    # 2. Parcel weight in kilograms
    # Client rule: weight cannot be negative
    weight_kg: float = Field(..., ge=0)

    # 3. Number of parcels waiting at the hub
    # Client rule: backlog cannot exceed 9000
    hub_backlog: int = Field(..., le=9000)

    # 4. Delivery area tier
    pin_code_tier: int = Field(...)

    # 5. Declared parcel value in rupees
    declared_value_rs: int = Field(...)

    # 6. Number of hub-to-hub transfers
    transfers: int = Field(...)

    # 7. Delivery service selected
    service: str = Field(...)

    # 8. Destination category
    destination: str = Field(...)
