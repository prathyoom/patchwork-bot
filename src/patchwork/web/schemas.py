"""Pydantic request models for the Patchwork web API."""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field


class CreateGameRequest(BaseModel):
    humanPlayer: Literal[0, 1] = 0
    opponent: Literal["random", "genetic", "mcts", "geometry_mcts"] = "random"
    seed: Optional[int] = None
    shufflePatches: bool = False


class AdvanceRequest(BaseModel):
    type: Literal["advance"]


class BuyPatchRequest(BaseModel):
    type: Literal["buy_patch"]
    marketOffset: int = Field(ge=0, le=2)
    orientation: int = Field(ge=0, le=7)
    x: int = Field(ge=0, le=8)
    y: int = Field(ge=0, le=8)


class PlaceSpecialRequest(BaseModel):
    type: Literal["place_special"]
    x: int = Field(ge=0, le=8)
    y: int = Field(ge=0, le=8)


ActionRequest = Annotated[
    Union[AdvanceRequest, BuyPatchRequest, PlaceSpecialRequest],
    Field(discriminator="type"),
]
