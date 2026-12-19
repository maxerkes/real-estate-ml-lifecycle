from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


Binary = Literal[0, 1]

NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]


class PredictRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        strict=True,
    )

    CONSTRUCTEDAREA: Annotated[float, Field(gt=0)]
    ROOMNUMBER: NonNegativeInt
    BATHNUMBER: NonNegativeInt

    HASTERRACE: Binary
    HASLIFT: Binary
    HASAIRCONDITIONING: Binary

    AMENITYID: Literal[1, 2, 3]

    HASPARKINGSPACE: Binary
    ISPARKINGSPACEINCLUDEDINPRICE: Binary
    PARKINGSPACEPRICE: NonNegativeFloat

    HASNORTHORIENTATION: Binary
    HASSOUTHORIENTATION: Binary
    HASEASTORIENTATION: Binary
    HASWESTORIENTATION: Binary

    HASBOXROOM: Binary
    HASWARDROBE: Binary
    HASSWIMMINGPOOL: Binary
    HASDOORMAN: Binary
    HASGARDEN: Binary

    ISDUPLEX: Binary
    ISSTUDIO: Binary
    ISINTOPFLOOR: Binary

    FLOORCLEAN: Annotated[int, Field(ge=-1, strict=False)] | None
    FLATLOCATIONID: Literal[1, 2] | None

    CADCONSTRUCTIONYEAR: Annotated[int, Field(gt=0, le=2018)]
    CADMAXBUILDINGFLOOR: NonNegativeInt
    CADDWELLINGCOUNT: PositiveInt

    CADASTRALQUALITYID: Annotated[int, Field(ge=0, le=9, strict=False)] | None

    BUILTTYPEID_1: Binary
    BUILTTYPEID_2: Binary
    BUILTTYPEID_3: Binary

    DISTANCE_TO_CITY_CENTER: NonNegativeFloat
    DISTANCE_TO_METRO: NonNegativeFloat
    DISTANCE_TO_CASTELLANA: NonNegativeFloat

    LONGITUDE: Annotated[float, Field(ge=-4.0, le=-3.4)]
    LATITUDE: Annotated[float, Field(ge=40.2, le=40.7)]


class PredictResponse(BaseModel):

    prediction: float
    currency: Literal["EUR"] = "EUR"
    model_version: str
    request_id: str


class HealthResponse(BaseModel):

    status: str
    model_loaded: bool


class VersionResponse(BaseModel):

    service_version: str
    model_name: str
    model_version: str
    run_id: str
    n_features: int
